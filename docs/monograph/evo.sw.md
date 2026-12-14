# **Mageuzi ya Miundo ya Mitandao ya Neva, Mifumo ya Kihisabati na Algoriti za Mafunzo (1958–2027): Monografia ya Kihistoria, Vipimo Linganishi, Utekelezaji Rejea na Marejeleo**

**Mwandishi:** Aleksei Boklag · **Leseni:** maandishi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), orodha za msimbo MIT · Imechapishwa katika [basalt](https://github.com/goodmai/basalt), 26 Novemba 2026 · Imetafsiriwa kutoka nakala asili ya Kirusi kwa msaada wa AI; [toleo la Kirusi](evo.ru.md) ndilo rasmi. · Lugha: [Русский](evo.ru.md) · [English](evo.en.md) · [Français](evo.fr.md) · [Español](evo.es.md) · [中文](evo.zh.md) · [العربية](evo.ar.md) · [日本語](evo.ja.md) · [Bahasa Indonesia](evo.id.md) · **Kiswahili**

Katika miongo saba ya maendeleo — kutoka mashine ya maunzi ya Mark I perceptron (1958) hadi modeli mseto chache za vigezo trilioni, mifumo ya usemi ya njia mbili kamili (*full-duplex*) na transfoma za mtawanyiko zenye kina cha kujirudia mwishoni mwa 2026–2027 — nadharia na uhandisi wa mitandao ya neva vimebadilika kando ya mihimili minne ya msingi ya kihisabati: **topolojia ya uelekezaji wa uzito** (kutoka matriki nzito hadi Mixture-of-Experts yenye mgawanyo mwembamba katika nafasi-ndogo iliyofichika), **ubanaji wa muktadha wa muda** (kutoka RNN zisizo za mstari na umakini wa kimraba ![](images/image1.png) hadi modeli pacha za nafasi ya hali, kanuni ya delta na umakini mchache unaoendana na maunzi), **kina cha ukokotoaji cha kujirudia** (kutoka miunganisho ya baki hadi miunganisho ya juu iliyoelekezwa kwenye uso wa Birkhoff na mizunguko ya kufikiri iliyofichika) na **usafirishaji wa uwezekano endelevu na kipande-kipande** (kutoka mipaka ya mabadiliko hadi mitiririko iliyonyoshwa ya Flow Matching, visimbaji-visimbuzi vya kisababishi vya 3D na ukadiriaji wa vekta za baki za sauti)1. Monografia hii inawasilisha ujenzi upya endelevu wa mwaka baada ya mwaka wa mageuzi haya, kwa usahihi wa mwaka mmoja kamili kwa kila sura katika kipindi chote cha miaka 70 kuanzia **1958 hadi 2027**. Inaanza na mwongozo wa usomaji na faharasa kali ya alama za tensa, na kufunga na majedwali ya muhtasari wa vipimo vilivyothibitishwa (Kiambatisho A), utekelezaji rejea unaotekelezeka wa PyTorch wa mifumo yote mikuu (Kiambatisho B) na fahirisi ya marejeleo iliyopangwa ya **makala za kisayansi 445, vitabu vya msingi na hazina huria**6.  
Wakati wa kutafsiri vipimo vya kijaribio, tahadhari mbili za kimbinu lazima zizingatiwe kufikia **25 Novemba 2026**. Kwanza, matokeo ya miundo kinara ya 2025–2026 (DeepSeek-V3.2 na V4 Pro, Kimi K2.5 na K3, Qwen3.8, Gemma 4, GLM-5, Nemotron 3 na 3.5, Wan 2.2, LTX-2.5, PersonaPlex) yanategemea kwa kiasi kikubwa bajeti ya kufikiri iliyotengwa wakati wa ubashiri (reasoning\_effort, urefu wa njia ya CoT), umbizo la ukadiriaji wa vipimo (BF16, FP8, MXFP4, NVFP4) na itifaki za tathmini; kwa hiyo maandishi na majedwali ya Kiambatisho A hutofautisha data kutoka ripoti za kiufundi za watengenezaji na vipimo huru (Artificial Analysis, Epoch AI, InferenceX, Full-Duplex-Bench)10. Pili, sura ya **2027** inategemea pekee kazi zilizonukuliwa kufikia Novemba 2026 ambazo zimekubaliwa katika makala za mikutano ya majira ya baridi–masika ya 2027 (WACV 2027, AAAI/IAAI 2027, WSDM 2027, DATE 2027), na mawasilisho huria yaliyopitiwa na wenzao ya ICLR 2027 kwenye jukwaa la OpenReview, bila ubashiri wa kubahatisha15.

## **Utangulizi: Usanifu Mkuu wa Mageuzi ya Mitandao ya Neva na Mwongozo wa Usomaji**

Historia ya ujifunzaji wa kina mara nyingi husimuliwa kama mfululizo wa "majira ya baridi" yasiyoungana na miruko ya ghafla ya kijaribio, lakini uchambuzi wa vyanzo vya msingi unafichua ukoo endelevu wa kihisabati wa mawazo7. Mbinu endelevu ya milinganyo ambatanishi (*adjoint-equation*) ya Henry Kelley (1960), kushuka kwa mwinuko wa nasibu wa mwisho-hadi-mwisho wa Shun'ichi Amari kwa mitandao ya safu tano (1967), mitandao ya kipolinomia ya safu nane ya Alexey Ivakhnenko (1965–1971) na unyumbulishaji wa kiotomatiki wa hali ya nyuma wa Seppo Linnainmaa (1970, 1976\) viliunda zana kamili za uchambuzi wa mafunzo muda mrefu kabla ya uenezaji nyuma (*backpropagation*) kuenea mwaka 1986 7. Kiungo cha moja kwa moja cha kinasaba vilevile kinaunganisha kanuni ya marekebisho ya makosa ya Widrow–Hoff (1960) na Fast Weight Programmers (1991–1992, 2021\) na transfoma za kisasa za mstari zinazotegemea kanuni ya delta (DeltaNet, Gated DeltaNet, Kimi Delta Attention, RWKV-7), zikiwa zimeundwa upya kuwa shughuli za matriki za vizuizi sambamba kwenye viini vya tensa vya GPU9.  
Kwa mtazamo mpana, mwelekeo wa miaka 70 unafupika kuwa muunganiko wa mistari minne iliyokuwa imetengwa kihistoria, katika enzi tatu za kiteknolojia, kuwa safu moja ya aina nyingi (*multimodal stack*) ya 2026–2027 1:

| Mhimili wa usanifu | Msingi wa kawaida (1958–2011) | Enzi ya mitandao ya kina na umakini (2012–2023) | Kiini kilichoungana (2024–2027) |
| :---- | :---- | :---- | :---- |
| **Uwezo wa uzito na uelekezaji** | Perceptron, MLP, mchanganyiko wa ndani wa wataalamu MoE (1991) | Sparsely-Gated MoE, Switch Top-1, Mixtral Top-2 | **LatentMoE** nyembamba ya Pamoja \+ Iliyoelekezwa yenye usawazishaji bila hasara ya ziada (hakuna adhabu za hasara saidizi)27 |
| **Kumbukumbu ya muktadha wa muda** | Mitandao ya Amari–Hopfield, RNN, LSTM yenye lango la kusahau, Fast Weights | Umakini wenye skela ![](images/image1.png), RoPE, GQA, FlashAttention, S4, Mamba | Mseto wa 3:1 (**Gated DeltaNet / KDA / Mamba-3** \+ **MLA / DSA / CSA**) wenye dirisha la tokeni 1M+4 |
| **Topolojia na kina cha ukokotoaji** | Neocognitron, LeNet, visimbaji-visimbuzi vya safu-kwa-safu, urekebishaji wa uzito | ResNet, Pre-LN, RMSNorm, ACT, Universal Transformer, DEQ, ViT | Miunganisho ya juu kwenye politopu ya Birkhoff (**mHC**), **Attention Residuals** na mitandao yenye mizunguko (**Huginn, Ouro, PLT**)2 |
| **Usafirishaji wa uwezekano na kodeki** | Mashine za Boltzmann, RBM (CD\-![](images/image2.png)), Score Matching na DSM (2005–2011) | VAE, GAN, VQ-VAE, DDPM/SDE, SoundStream/EnCodec (RVQ), LDM, DiT | **Rectified Flow / MMDiT**, upatanisho wa **REPA**, mtawanyiko wa maandishi uliofunikwa (**dLLM**) na kodeki ya Full-Duplex **Mimi** (12.5 Hz)26 |

Kwa matumizi bora ya rejea hii, mpangilio ufuatao wa usomaji unapendekezwa:

> 1. **Mfumo mmoja wa alama (sehemu inayofuata):** kabla ya kusoma fomula na msimbo, rejelea faharasa ya vipimo vya tensa na mifumo ishirini na miwili ya msingi — inaondoa utofauti kati ya istilahi za nadharia ya udhibiti (SSM), fizikia ya takwimu (mtawanyiko) na uchakataji wa usemi (transducers na kodeki).  
> 2. **Utafutaji wa kihistoria na wa kikoa katika sura (1958–2027):** kila moja ya sura 70 ina kichwa cha mwaka na imepewa, katika mstari wake wa kwanza, lebo za kikoa (Foundations, Optimization, Encoder, Attention/LLM, MoE, Loops/SSM, Diffusion, Video, STT, TTS, STS). Ndani ya sura utapata mnyumbuliko wa kihisabati wa utaratibu mkuu wa mwaka huo, uwiano wake wa kiukokotoaji, na marejeleo ya umbo (Na. 1)–(Na. 445\) kwenda fahirisi kamili ya marejeleo.  
> 3. **Uthibitishaji wa kiasi (Kiambatisho A):** kwa ulinganisho wa haraka wa modeli tumia Jedwali A.1 (fahirisi ya mwaka-kwa-mwaka ya miaka 70) na Majedwali ya wasifu A.2–A.6 (miundo na vipimo linganishi vya LLMs, modeli zenye mizunguko na mtawanyiko, vizalishaji vya video, mifumo ya usemi na maktaba huria).  
> 4. **Utekelezaji wa kihandisi (Kiambatisho B):** orodha kumi na mbili za kimoduli za PyTorch (B.1–B.12) zinakuwezesha kuhama kutoka milinganyo ya uchambuzi moja kwa moja hadi msimbo wa tensa unaofanya kazi kwa kila utaratibu.

## **Faharasa ya Istilahi na Alama za Kihisabati**

Jedwali lililo hapa chini linaweka vipimo na viendeshaji vya pamoja vinavyotumika katika sura zote na orodha za monografia:

| Alama | Kitu cha kihisabati na kipimo | Maana ya kimaumbile / kialgoriti |
| :---- | :---- | :---- |
| **![](images/image3.png)** | Nambari asilia ![](images/image4.png) | Ukubwa wa kundi dogo (![](images/image5.png)), urefu wa mfuatano wa tokeni au fremu (![](images/image6.png)), kipimo kilichofichika cha modeli (![](images/image7.png) au ![](images/image8.png)) |
| ![](images/image9.png) | Nambari asilia ![](images/image4.png) | Idadi ya safu halisi za kipekee (![](images/image10.png)) na idadi ya mizunguko ya kujirudia katika kina / mizunguko (![](images/image11.png))3 |
| ![](images/image12.png) | Nambari asilia ![](images/image4.png) | Idadi ya vichwa vya hoja (![](images/image13.png)), idadi ya vichwa vya ufunguo-thamani (![](images/image14.png) katika GQA/MQA) na kipimo cha kichwa kimoja (![](images/image15.png))30 |
| ![](images/image16.png) | Vekta ![](images/image17.png) | Vekta ya pembejeo katika hatua ![](images/image18.png) na hali iliyofichika katika safu ![](images/image19.png) katika hatua ![](images/image18.png) |
| ![](images/image20.png) | Matriki ![](images/image21.png) au vekta ![](images/image22.png) | Hali ya kujirudia yenye ukubwa maalum (uzito wa haraka / kumbukumbu ya ushirikiano) katika SSMs na umakini wa mstari25 |
| ![](images/image23.png) | Viendeshaji vya tensa vya jozi | Bidhaa ya Hadamard ya kipengele-kwa-kipengele (![](images/image24.png)) na bidhaa ya nje / Kronecker (![](images/image25.png)) |
| ![](images/image26.png) | Chaguo-msingi za vichochezi zisizo za mstari | Sigmoid ya kilojistiki ![](images/image27.png) na chaguo-msingi ![](images/image28.png) (Swish-1) |
| ![](images/image29.png) | Kiutendaji ![](images/image30.png) | Mchepuko wa Kullback–Leibler ![](images/image31.png) |

Hapa chini kuna tafsiri kali za mifumo mikuu ya kimuundo na kialgoriti:

* **Unyumbulishaji wa Kiotomatiki wa Hali ya Nyuma (Reverse-Mode Automatic Differentiation / Backpropagation)** — algoriti ya ukokotoaji halisi wa mwinuko wa chaguo-msingi la hasara la skela ![](images/image32.png) kuhusiana na nodi zote za grafu ya ukokotoaji isiyo na mzunguko katika muda unaolingana na mkondo mmoja wa mbele, kwa kueneza kwa kujirudia vinyumbuo ambatanishi ![](images/image33.png) kutoka pato kwenda pembejeo7.  
* **Muda wa Ukokotoaji Unaobadilika (Adaptive Computation Time, ACT / Early Exit Gate)** — utaratibu wa kugawa kwa kubadilika idadi ya mizunguko ya kujirudia ![](images/image34.png) kwa kila tokeni kupitia lango la kusimamisha linalojifunzwa ![](images/image35.png), jambo linalowezesha kutumia shughuli nyingi zaidi za hesabu kwenye nafasi ngumu kimantiki41.  
* **Uzito wa Haraka na Mafunzo Wakati wa Majaribio (Fast Weights / Test-Time Training, TTT)** — vigezo vya mtandao mdogo wa ndani au vya matriki ya kumbukumbu ya ushirikiano ![](images/image36.png), ambavyo husasishwa kwa kubadilika wakati wa ubashiri (kupitia kanuni ya Hebb, kanuni ya delta au hatua ya kushuka kwa mwinuko kwenye hasara inayojisimamia) ili kubana muktadha mrefu katika kiasi maalum cha kumbukumbu44.  
* **Ukadiriaji wa Vekta, Baki na Skela yenye Kikomo (VQ / RVQ / FSQ)** — ubadilishaji wa vekta endelevu iliyofichika ![](images/image37.png) kuwa thamani kipande-kipande kwa kutafuta kipengele cha karibu zaidi cha kitabu cha misimbo (VQ), kwa ukadiriaji wa msururu wa mabaki juu ya vitabu vya misimbo ![](images/image38.png) (Residual VQ katika SoundStream, EnCodec, Mimi), au kwa ukadiriaji wa moja kwa moja wa kuratibu kwenye kimiani cha nambari kamili chenye kikomo bila kitabu cha misimbo kinachojifunzwa (Finite Scalar Quantization katika CosyVoice 3\)46.  
* **Umakini wa Hoja za Vikundi (GQA) na Umakini wa Hoja Nyingi (MQA)** — kushiriki seti moja ya mielekeo ya funguo na thamani ![](images/image39.png) kati ya vichwa vyote vya hoja ![](images/image13.png) (![](images/image40.png), MQA) au ndani ya vikundi ![](images/image14.png) (![](images/image41.png), GQA) ili kupunguza kwa kiasi kikubwa ukubwa wa kache ya KV na trafiki kutoka kumbukumbu ya video ya HBM wakati wa usimbuzi39.  
* **Umakini Uliofichika wa Vichwa Vingi (Multi-Head Latent Attention, MLA)** — utaratibu unaoelekeza hali iliyofichika katika vekta moja ya daraja la chini ![](images/image42.png) (![](images/image43.png)) yenye tawi tofauti la kipimo kidogo kwa usimbaji wa nafasi wa Decoupled RoPE; wakati wa ubashiri ni kipengele kilichobanwa tu kinachohifadhiwa kwenye kache, na kupunguza kumbukumbu ya kache ya KV kwa 93.3% katika ngazi ya modeli (hadi 98.24% kwa kila safu ikilinganishwa na MHA ya vichwa 128)50.  
* **Uboreshaji wa Sera Linganishi wa Kikundi (Group Relative Policy Optimization, GRPO)** — algoriti ya ujifunzaji wa uimarishaji bila mtandao tofauti wa mkosoaji (*value model*), inayokadiria faida ![](images/image44.png) kwa kusawazisha zawadi ndani ya kikundi cha njia ![](images/image45.png) zilizozalishwa kwa ombi moja53.  
* **Kanuni ya delta katika umakini wa mstari (DeltaNet / Gated DeltaNet / KDA)** — kubadilisha uandishi wa nyongeza ![](images/image46.png) na uakisi uliopanuliwa wa Householder wenye upunguzaji ![](images/image47.png), ambao hufuta thamani ya zamani iliyohifadhiwa chini ya ufunguo ![](images/image48.png) kabla ya kuandika thamani mpya ![](images/image49.png) (ambapo ![](images/image50.png) ni skela ![](images/image51.png) katika GDN au matriki ya ulalo ![](images/image52.png) katika KDA)24.  
* **Mtawanyiko kipande-kipande wa maandishi (Masked / Uniform Diffusion Language Models, dLLM / MDM / UDLM)** — modeli za lugha zisizojirejelea zinazotegemea transfoma ya pande mbili ambazo hurejesha tokeni sambamba kutoka vinyago vya \[MASK\] (MDM: MDLM, LLaDA, Dream, Mercury) au kutoka mbadala wa nasibu wa msamiati (UDLM) kwa kupunguza mpaka wenye uzito wa uwezekano wa mabadiliko35.  
* **Upatanisho wa Uwakilishi (REPA / JEPA)** — familia ya kanuni za mafunzo: katika kuelewa ulimwengu wa kuona (I-JEPA, V-JEPA), mtandao hubashiri uwakilishi uliofichika wa vizuizi vilivyofunikwa katika nafasi ya kisimbaji cha EMA bila kuzalisha pikseli; katika uzalishaji wa mtawanyiko (REPA), safu za kati za DiT hupatanishwa, kwa mfanano wa kosaini, na sifa za mwalimu wa maono aliyefunzwa awali (kwa mfano, DINOv2)36.  
* **Miunganisho ya Juu Iliyodhibitiwa na Uso (Manifold-Constrained Hyper-Connections, mHC)** — upanuzi wa mkondo wa baki wa transfoma kutoka vekta moja ![](images/image17.png) hadi njia sambamba ![](images/image53.png) ![](images/image54.png), ambapo matriki ya uchanganyaji wa njia inaelekezwa na algoriti ya Sinkhorn–Knopp kwenye politopu ya Birkhoff ya matriki za nasibu mara mbili kwa uenezaji wa ishara usiopanuka (![](images/image55.png)) katika kina chochote2.  
* **Modeli za Nafasi ya Hali Zenye Muundo (Structured State Space Models, SSM / S4 / Mamba)** — mifumo ya kimienendo ya mstari ![](images/image56.png), iliyogawanywa kwa hatua ![](images/image57.png); katika SSM za uchaguzi (Mamba-1/2/3) vigezo ![](images/image58.png) hutegemea pembejeo, jambo linalotoa mafunzo sambamba ya mstari katika ![](images/image6.png) na kumbukumbu thabiti ![](images/image59.png) kwa kila hatua wakati wa ubashiri32.  
* **Ubashiri wa Tokeni Nyingi (Multi-Token Prediction, MTP)** — muundo wa mafunzo na usimbuzi wa kujibashiri (*self-speculative decoding*) ambapo, juu ya shina la pamoja la modeli, vichwa vya msururu hubashiri tokeni kadhaa zijazo za maandishi au ngazi za baki za vitabu vya misimbo vya sauti vya RVQ29.  
* **Momenti ya Matriki Iliyowekwa Ulalo (Orthogonalized Matrix Momentum, Muon / MuonClip)** — kiboreshaji kwa safu za matriki za vipimo viwili kinachobadilisha skela ya mwinuko ya kuratibu-kwa-kuratibu kwa uwekaji ulalo wa makadirio wa matriki ya momenti ![](images/image60.png) kupitia mizunguko ya polinomiali ya Newton–Schulz (![](images/image61.png)), kikisawazisha spektra ya thamani za kipekee ya hatua ya usasishaji65.  
* **Miunganisho ya baki yenye umakini juu ya kina (Attention Residuals, AttnRes)** — kubadilisha jumla tuli ya matokeo ya safu zote zilizotangulia kwa umakini wa softmax unaojifunzwa kando ya mhimili wa kina (juu ya vizuizi vilivyotangulia), jambo linaloondoa ufifishaji wa kanuni ya sifa katika transfoma za kina za Pre-LN34.  
* **Modeli za Usemi-hadi-Usemi za Njia Mbili Kamili (Full-Duplex Speech-to-Speech, STS)** — miundo (Moshi, PersonaPlex, NemotronLabs VoiceChat) inayochakata kwa pamoja mtiririko unaoingia wa tokeni za sauti za mtumiaji na kuzalisha mitiririko sambamba ya "mazungumzo ya ndani" (maandishi) na tokeni za sauti za jibu, bila kugawanya katika zamu za mazungumzo, jambo linalosaidia kukatiza na viitikio kwa ucheleweshaji wa ms 160–205 68.  
* **Upachikaji wa Nafasi wa Mzunguko (Rotary Position Embedding, RoPE / p-RoPE / 3D-RoPE / TMRoPE)** — usimbaji wa nafasi linganishi kwa kuzungusha jozi za kuratibu za hoja ![](images/image62.png) na kuratibu za ufunguo ![](images/image63.png) kwa pembe ![](images/image64.png), ili bidhaa ya nukta ![](images/image65.png) itegemee umbali ![](images/image66.png) pekee; inapanuka hadi kuzungusha sehemu ya nafasi-ndogo (![](images/image67.png)\-RoPE) na kwenye mihimili ya nafasi-muda ya video na sauti (3D-RoPE, TMRoPE)71.  
* **Mchanganyiko Mchache wa Wataalamu (Sparse Mixture-of-Experts, MoE / LatentMoE)** — kubadilisha safu nzito ya FFN na kundi la mitandao midogo ya wataalamu ![](images/image68.png), huku wataalamu ![](images/image69.png) wakiwashwa kwa kila tokeni; katika **LatentMoE** vekta ya pembejeo kwanza hubanwa kuwa nafasi iliyofichika ya kipimo kidogo ili kupunguza trafiki ya kusoma uzito na uhamisho wa All-to-All kati ya seva27.  
* **Umakini mchache unaoendana na maunzi (NSA / DSA / CSA)** — mifumo ya umakini mchache inayojifunzwa (Native Sparse Attention, DeepSeek Sparse Attention, Compressed Sparse Attention) inayotumia ubanaji wa vizuizi wa kihierarkia au kiashiria chepesi (*lightning indexer*) kuchagua funguo top\-![](images/image2.png) kwa kila hoja, ikipunguza ugumu wa umakini kutoka ![](images/image1.png) hadi ![](images/image70.png)31.  
* **Transfoma yenye kina cha kujirudia (Looped / Recurrent-Depth Transformer, PLT)** — muundo wenye ushiriki wa uzito kando ya kina ambao hupitisha hali iliyofichika kupitia kizuizi cha pamoja cha safu mara ![](images/image11.png) (Huginn, Ouro); katika **Parallel Loop Transformer (PLT)**, mizunguko ya mfululizo ya tokeni jirani hupangwa kama bomba ndani ya mkondo mmoja sambamba (Cross-Loop Parallelism)3.  
* **Mitiririko iliyonyoshwa na Flow Matching (Flow Matching / Rectified Flow)** — mafunzo ya ODE zalishi ![](images/image71.png) kwa urejeshaji wa moja kwa moja wa uwanja wa kasi kando ya muunganiko wa mstari ![](images/image72.png) kati ya data na kelele ya Gaussian, jambo linalowezesha uzalishaji wa haraka wa hakika katika idadi ndogo ya hatua za Euler5.  
* **Transducer ya Tokeni na Muda (Token-and-Duration Transducer, TDT)** — upanuzi wa kisimbuzi cha ASR cha mtiririko RNN-T kinachobashiri kwa pamoja tokeni ya neno-ndogo na idadi ya fremu za sauti ![](images/image73.png) inayofunika, ili kuruka vipande tuli na mapumziko wakati wa ubashiri79.

## **1958**

**Vikoa:** Foundations  
Hatua ya kuanzia ya mafunzo ya kiparameta ya mitandao ya neva bandia ilikuwa kuchapishwa na Frank Rosenblatt kwa *"The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain"* katika jarida la *Psychological Review* (Na. 1\) na utekelezaji wa maunzi wa mashine ya Mark I Perceptron katika Maabara ya Anga ya Cornell (awali ikiigwa kwenye kompyuta kuu ya IBM 704\)82. Tofauti na vipengele tuli vya mantiki vya McCulloch na Pitts (1943), *perceptron* ya Rosenblatt ilitenganisha retina ya vihisi (kitengo cha ![](images/image74.png)), safu ya mielekeo ya ushirikiano ya nasibu isiyo ya mstari (kitengo cha ![](images/image75.png), sifa ![](images/image76.png)) na kijumlishi cha kizingiti kinachofunzwa (kitengo cha ![](images/image11.png)) kinachofafanua uso wa utenganishaji (*separating hyperplane*):  
![](images/image77.png)  
Kanuni ya marekebisho ya makosa ilisasisha uzito ![](images/image78.png) tu kwenye sampuli zilizoainishwa vibaya ![](images/image79.png), ambapo ![](images/image80.png), kwa fomula ![](images/image81.png)83. Katika mwaka huohuo wa 1958, monografia ya John von Neumann *"The Computer and the Brain"* (Na. 2) ilitolewa baada ya kifo chake; ilikuwa ya kwanza kutofautisha muundo sambamba sana na wa masafa ya chini wa kumbukumbu ya sinapsi ya ubongo na kizuizi cha mfululizo cha kompyuta za kidijitali. Ingawa Rosenblatt tayari alifikiria mifumo ya safu nyingi mwaka 1958, alikosa algoriti inayonyumbulika kwa kinyumbuo ya ugawaji wa sifa/lawama (*credit assignment*) kwa safu zilizofichika7.

## **1959**

**Vikoa:** Encoder Foundations  
Mwaka 1959 nguzo tatu za kidhana za mitandao ya kina ya baadaye ziliibuka: utaratibu wa kihierarkia wa kineurofiziolojia wa vichujio vya kuona, utambuzi sambamba wa msururu, na ujenzi-binafsi wa chaguo-msingi la tathmini baada ya muda. David Hubel na Torsten Wiesel, katika makala katika *The Journal of Physiology* (Na. 3\), waligundua katika gamba la kuona la paka nyanja za ndani za upokeaji zinazochagua mwelekeo, ambazo zikawa mfano wa kibiolojia wa viini vya mkunjo (*convolutional kernels*)85. Wakati huohuo, Oliver Selfridge aliwasilisha katika kongamano la Teddington muundo wa **Pandemonium** (Na. 4\) — utaratibu sambamba wa "mashetani wa sifa", "mashetani wa utambuzi" wanaowapa uzito, na "shetani wa uamuzi" wa juu anayechagua jibu la juu zaidi ![](images/image82.png)87. Katika mwaka huohuo, Arthur Samuel alichapisha katika *IBM Journal of Research and Development* kazi yake maarufu kuhusu mchezaji wa dama anayejifunza mwenyewe (Na. 5), akiimarisha istilahi *machine learning* na kuanzisha usasishaji wa uzito wa polinomiali ya tathmini kwa tofauti kati ya tathmini za nafasi ya sasa na inayofuata — mfano wa moja kwa moja wa mbinu ya tofauti ya muda (*temporal-difference*, TD learning) na wa mkosoaji katika ujifunzaji wa uimarishaji.

## **1960**

**Vikoa:** Foundations Optimization  
Mpito kutoka kanuni ya kizingiti yenye mpasuko ya *perceptron* kwenda uboreshaji laini wa mwinuko ulifanywa na Bernard Widrow na Marcian Hoff, waliowasilisha nodi ya mstari inayobadilika **ADALINE** na algoriti ya mraba mdogo wa wastani **LMS** (Widrow–Hoff / Kanuni ya Delta, Na. 6\)88. Uvumbuzi mkuu wa ADALINE ulikuwa kuwa kosa lilikokotolewa kutoka pato endelevu la mstari ![](images/image83.png) *kabla* ya kikadiriaji cha kizingiti cha jozi mbili. Kushuka kwa mwinuko wa nasibu kwenye kosa la papo hapo la mraba ![](images/image84.png) kulitoa kanuni ya kawaida ya delta:  
![](images/image85.png)  
Ni mlinganyo huuhuu haswa — ukiandikwa upya kwa matriki ya kumbukumbu ya ushirikiano katika umbo ![](images/image86.png) — ambao unaunda msingi wa transfoma za kisasa za mstari **DeltaNet** na **Gated DeltaNet** (2024–2026)25. Katika mwaka huohuo wa 1960, Henry Kelley alichapisha katika *ARS Journal* makala *"Gradient Theory of Optimal Flight Paths"* (Na. 7), akinyumbulisha mbinu endelevu ya milinganyo ambatanishi kwa kueneza nyuma vinyumbuo vya kiutendaji cha gharama kando ya njia ya mfumo wa kimienendo — mtangulizi wa kiuchambuzi wa uenezaji nyuma pamoja na Neural ODE7.

## **1961**

**Vikoa:** Loops Memory Foundations  
Mwaka 1961 mtaalamu wa saibanetiki wa Kijerumani Karl Steinbuch alichapisha katika juzuu la kwanza la jarida la *Kybernetik* makala *"Die Lernmatrix"* ("Matriki ya Kujifunza", Na. 8\) — muundo wa kwanza wa matriki wa kumbukumbu ya ushirikiano tofauti (*heteroassociative memory*) kwenye kimiani cha waya zinazopishana91. Katika matriki ya Steinbuch, vekta ya sifa za pembejeo ![](images/image87.png) na msimbo wa darasa ![](images/image88.png) ziliunganishwa kwa kanuni ya ndani ya aina ya Hebb ![](images/image89.png), na urejeshaji ulifanywa kwa uzidishaji sambamba wa matriki na vekta ![](images/image90.png) kwa uchaguzi wa ushindani wa kilele. Kialjebra, "matriki ya kujifunza" iliweka mfano wa awali wa kumbukumbu za kisasa za ushirikiano za mstari za ufunguo–thamani ![](images/image91.png). Katika mwaka huohuo, Eduardo Caianiello, katika *Journal of Theoretical Biology* (Na. 9\), aligawanya mienendo ya mitandao ya neva katika vipimo viwili vya muda vilivyounganishwa: "milinganyo ya neva" ya haraka kwa utulivu wa vichocheo na "milinganyo ya kumbukumbu" ya taratibu kwa unyumbufu wa uzito wa sinapsi.

## **1962**

**Vikoa:** Foundations Encoder  
Mnamo Aprili 1962 mwanahisabati Albert Novikoff aliwasilisha uthibitisho mkali na mfupi wa **nadharia ya mlingano wa *perceptron*** (Na. 10; mipaka inayohusiana ilichapishwa mwaka huohuo na H. D. Block, Na. 13\)92. Novikoff alionyesha kuwa iwapo sampuli ![](images/image92.png) yenye kanuni ya pembejeo iliyofungwa ![](images/image93.png) inaweza kutenganishwa kimstari na vekta ya kitengo ![](images/image94.png) (![](images/image95.png)) kwa ukingo chanya ![](images/image96.png), basi algoriti ya *perceptron* inayoanza kutoka vekta ya sufuri ![](images/image97.png) hukoma baada ya usasishaji usiozidi ![](images/image98.png). Katika kila kosa, bidhaa ya nukta na mtoa-hukumu huongezeka kwa angalau ![](images/image99.png) (![](images/image100.png)), ilhali sharti la kosa ![](images/image101.png) huweka mpaka wa juu wa ukuaji wa mraba wa kanuni kuwa ![](images/image102.png) (![](images/image103.png)), ambapo unafuata mpaka usiotegemea kabisa kipimo cha nafasi ![](images/image104.png)83:  
![](images/image105.png)  
Katika mwaka huohuo ilitoka monografia ya muhtasari ya Frank Rosenblatt *"Principles of Neurodynamics"* (Na. 11), muundo wa mstari wa vipande **MADALINE** wa Bernard Widrow (Na. 12\) na makala maarufu ya Hubel na Wiesel (Na. 14), iliyoelezea mfuatano wa *seli sahili* (vigunduzi vya ndani vya mstari vya kingo) na *seli changamano* (ujumuishaji usiotegemea mabadiliko ya nafasi) katika gamba la kuona87.

## **1963**

**Vikoa:** Foundations Optimization  
Wakiendeleza jiometri ya ukingo wa utenganishaji ![](images/image99.png), Vladimir Vapnik na Alexander Lerner walichapisha katika jarida la *Avtomatika i Telemekhanika* (*Automation and Remote Control*) makala *"Pattern Recognition Using Generalized Portraits"* (Na. 15\)97. Badala ya kutafuta uso wowote wa utenganishaji, waandishi waliunda tatizo la uboreshaji wa kimraba la kutafuta **uso wa utenganishaji wenye ukingo mkubwa zaidi** (mfano wa mstari wa mbinu ya vekta tegemezi, SVM), ambao vekta yake ya kawaida inapanuliwa tu kwa vekta tegemezi za pembeni za sampuli ![](images/image106.png). Hivyo kanuni ya kudhibiti kanuni ya uzito ![](images/image107.png) kama kipimo cha uwezo wa kiainishaji iliingia katika nadharia ya ujifunzaji. Katika mwaka huohuo Steinbuch na Piske walichapisha katika *IEEE Transactions on Electronic Computers* uchambuzi wa matriki endelevu za kumbukumbu chini ya ishara zenye kelele (Na. 16), na Stuart Dreyfus alirahisisha mnyumbuliko wa kanuni ya mnyororo ya vizidishi ambatanishi kupitia upangaji programu unaobadilika (Na. 17\)7.

## **1964**

**Vikoa:** Optimization Foundations  
Mwaka 1964 zana tatu za kihisabati zilibuniwa ambazo zinafanya kazi moja kwa moja katika mifumo ya kisasa ya ujifunzaji wa kina. Boris Teodorovich Polyak alichapisha katika *Zhurnal Vychislitel'noi Matematiki i Matematicheskoi Fiziki* (*USSR Computational Mathematics and Mathematical Physics*) mbinu ya kasi ya **"mpira mzito" (Heavy-Ball Momentum)** (Na. 18\) ya kuharakisha kushuka kwa mwinuko katika matatizo yenye umbo la bonde lisilo na uwiano mzuri100:  
![](images/image108.png)  
Sehemu ya kasi ya kudumu ![](images/image109.png) hukandamiza mitikisiko ya pembeni ya mwinuko na kupunguza nambari halisi ya hali ya tatizo la kimraba kutoka ![](images/image110.png) hadi ![](images/image111.png). Wakati huohuo, Mark Aizerman, Emmanuil Braverman na Lev Rozonoer walianzisha katika *Avtomatika i Telemekhanika* **mbinu ya chaguo-msingi za uwezo** (*method of potential functions*, Na. 19\) — uthibitisho mkali wa *hila ya kiini* (*kernel trick*) ![](images/image112.png), inayohusiana moja kwa moja na ufafanuzi wa kiini wa baadaye wa umakini wa mstari20. Katika mwaka huohuo, Robert Wengert aliwasilisha katika *Communications of the ACM* (Na. 20\) algoriti ya programu ya **unyumbulishaji wa kiotomatiki wa hali ya mbele (Forward-Mode AD)** juu ya orodha ya shughuli za msingi.

## **1965**

**Vikoa:** Foundations Optimization  
Mwaka 1965 Alexey Grigorievich Ivakhnenko na Valentin Grigorievich Lapa walichapisha monografia *"Cybernetic Predicting Devices"* (Na. 21), wakielezea algoriti za kwanza zinazofanya kazi za mafunzo ya safu-kwa-safu ya ***perceptrons* za kina za safu nyingi** zenye idadi yoyote ya safu zilizofichika7. Kila nodi ya mtandao ilikokotoa polinomiali ya kimraba ya Kolmogorov–Gabor yenye bidhaa za kuzidisha za pembejeo (![](images/image113.png) — mtangulizi wa kialjebra wa vizuizi vya malango GLU na SwiGLU), vigawo vilipatikana kwa mbinu ya mraba mdogo zaidi, na sampuli ya uthibitishaji ilichuja neuroni zilizokariri kupita kiasi kabla safu inayofuata haijajengwa7.  
Sambamba na hilo, Thomas Cover alithibitisha katika *IEEE Transactions on Electronic Computers* **nadharia ya msingi ya Cover kuhusu uwezo wa utenganishaji wa mstari** (Na. 22): idadi ya migawanyo ya jozi mbili inayoweza kutekelezwa kimstari ya nukta ![](images/image114.png) katika nafasi ya jumla ndani ya ![](images/image115.png) ni sawa na ![](images/image116.png), ambayo ni nusu kamili ya migawanyo yote ![](images/image117.png) wakati ![](images/image118.png) na huelekea sufuri kipeo wakati ![](images/image119.png). Ukweli huu wa kijiometri unaeleza hitaji la mielekeo mipana ya sifa katika safu zilizofichika za MLPs na MoEs. Mwaka ulikamilishwa na kitabu maarufu cha Nils Nilsson *"Learning Machines"* (Na. 23\)88 na mbinu ya mwinuko ya Ho–Kashyap kwa mifumo ya kutokuwa na usawa ya mstari (Na. 24).

## **1966**

**Vikoa:** Optimization Foundations  
Mwaka 1966 Yakov Zalmanovich Tsypkin, katika kazi yake *"Adaptation, Learning and Self-Learning in Automatic Systems"* (*Avtomatika i Telemekhanika*, Na. 25\), alipunguza kanuni zilizotawanyika za *perceptrons*, ADALINE na uchujaji kuwa tatizo moja la mabadiliko la **kupunguza thamani inayotarajiwa ya chaguo-msingi la hasara (hatari ya wastani)** ![](images/image120.png) kwa njia ya makadirio ya nasibu ya kujirudia ya Robbins–Monro ![](images/image121.png)105. Uundaji huu ukawa lugha ya kawaida ya nadharia ya kisasa ya uboreshaji wa mitandao ya neva. Katika mwaka huohuo Emmanuil Braverman alipanua mbinu ya chaguo-msingi za uwezo hadi tatizo la kujifunza-binafsi na uundaji wa makundi bila usimamizi (Na. 26\)20, na Lawrence Fogel, Alvin Owens na Michael Walsh walichapisha monografia *"Artificial Intelligence through Simulated Evolution"* (Na. 27), iliyofungua mwelekeo wa utafutaji wa mageuzi bila mwinuko.

## **1967**

**Vikoa:** Foundations Optimization  
Mnamo Juni 1967 Shun'ichi Amari alichapisha katika *IEEE Transactions on Electronic Computers* makala *"A Theory of Adaptive Pattern Classifiers"* (Na. 28\) — kazi ya kwanza katika historia ambapo **kushuka kwa mwinuko wa nasibu wa mwisho-hadi-mwisho (end-to-end SGD)** kulitumika kufunza mtandao wa neva wa safu nyingi wenye safu zilizofichika zisizo za mstari kwenye usambazaji usiotenganishwa kimstari7. Akibadilisha hatua ya kizingiti kwa chaguo-msingi laini za vichochezi zinazonyumbulika kwa kinyumbuo, Amari alinyumbulisha kanuni ya mnyororo ya kurekebisha uzito uliofichika ![](images/image122.png) na kwa majaribio akafunza kiainishaji cha safu 5 miaka kumi na tisa kabla ya chapisho la mwaka 1986 katika *Nature*7.  
Katika mwaka huohuo kazi mbili zenye umuhimu mkubwa wa baadaye zilitoka: Thomas Cover na Peter Hart walithibitisha mpaka wa kiusawazishaji wa kosa la kanuni ya jirani wa karibu zaidi (![](images/image123.png), Na. 29), wakiweka msingi wa kinadharia wa utafutaji wa vekta na mifumo ya RAG, huku Richard Sinkhorn na Paul Knopp wakichapisha katika *Pacific Journal of Mathematics* nadharia na algoriti ya kujirudia ya kusawazisha kwa zamu safumlalo na safuwima za matriki chanya kuwa umbo la nasibu mara mbili (Na. 30\) — kiendeshaji hichohicho cha **Sinkhorn–Knopp** ambacho mwishoni mwa 2025–2026 kilitoa uthabiti wa miunganisho ya juu ya njia nyingi **mHC** katika miundo ya DeepSeek2.

## **1968**

**Vikoa:** Foundations Loops  
Mwaka 1968 Alexey Ivakhnenko alirasimisha **Group Method of Data Handling (GMDH)** katika jarida la *Avtomatika* (Na. 31\)104, akipanga kimfumo ukuaji wa kiotomatiki wa mitandao ya kina ya kipolinomia yenye uchaguzi wa mara kwa mara wa neuroni bora zaidi na kusimamisha mapema kina kwenye seti huru ya uthibitishaji. Sambamba na hilo, Stephen Grossberg alichapisha katika *PNAS* modeli isiyo ya mstari ya ujifunzaji wa ushirikiano **Outstar** na mfumo wa milinganyo ya vinyumbuo kwa kumbukumbu ya muda mfupi (STM) na ya muda mrefu (LTM) (Na. 32\)109:  
![](images/image124.png)  
akithibitisha mlingano usio na masharti wa uzito wa sinapsi kuelekea uwiano wa nafasi wa ruwaza ya pembejeo. Katika mwaka huohuo Vladimir Vapnik na Alexey Chervonenkis walichapisha katika *Doklady Akademii Nauk SSSR* (*Proceedings of the USSR Academy of Sciences*) nadharia kuhusu mlingano sawa wa marudio ya kijaribio kuelekea uwezekano juu ya darasa la matukio, wakianzisha kipimo cha kimchanganyiko cha uwezo wa familia za chaguo-msingi — **kipimo cha Vapnik–Chervonenkis (VC-dimension)** (Na. 33).

## **1969**

**Vikoa:** Foundations Encoder Optimization  
Mwaka 1969 Marvin Minsky na Seymour Papert walitoa monografia ya uchambuzi *"Perceptrons: An Introduction to Computational Geometry"* (Na. 34\)7. Kwa kutumia nadharia ya kutobadilika kwa vikundi, waandishi walithibitisha kwa ukali kuwa *perceptron* ya safu moja yenye sifa za ndani za daraja lililofungwa haiwezi kutekeleza kiarifu cha usawa (*parity predicate*, ikiwemo **XOR** ya biti mbili) au kiarifu cha muunganiko wa kitopolojia. Ingawa waandishi walibainisha kuwa mitandao ya safu nyingi haina kikwazo hiki, ukosefu wa algoriti yenye ufanisi ya kufunza safu zilizofichika iliyojulikana sana Magharibi ulisababisha kupoa kwa shauku katika *connectionism* ndani ya jumuiya ya kitaaluma inayozungumza Kiingereza7.  
Hata hivyo, katika mwaka huohuo wa 1969 vipengele viwili muhimu vya ujifunzaji wa kina wa kisasa vilichapishwa. Arthur Bryson na Yu-Chi Ho, katika kitabu *"Applied Optimal Control"* (Na. 35\), waliandika fomula wazi za kipande-kipande za kueneza nyuma vizidishi vya Lagrange kupitia misururu ya hatua nyingi ![](images/image125.png)7. Wakati huohuo, Kunihiko Fukushima, katika makala *"Visual Feature Extraction by a Multilayered Network of Analog Threshold Elements"* (*IEEE Transactions on Systems Science and Cybernetics*, Na. 36\)85, alianzisha mtandao wa kuona wa safu nyingi wenye **virekebishaji vya nusu-wimbi vya analogi** ![](images/image126.png) — kihistoria matumizi ya kwanza ya chaguo-msingi cha kichochezi **ReLU** katika mitandao ya neva ya safu nyingi7.

## **1970**

**Vikoa:** Foundations Optimization  
Mwaka 1970 mwanahisabati wa Kifini Seppo Linnainmaa alitetea tasnifu yake ya shahada ya uzamili katika Chuo Kikuu cha Helsinki (Na. 37\)7, ambamo kwa mara ya kwanza aliunda na kutekeleza katika msimbo wa mashine algoriti ya jumla ya **unyumbulishaji wa kiotomatiki wa hali ya nyuma (Reverse-Mode Automatic Differentiation)** kwa grafu zozote za ukokotoaji. Iwapo ukokotoaji wa chaguo-msingi la hasara la skela ![](images/image127.png) umegawanywa katika nodi za msingi ![](images/image128.png) (![](images/image129.png)), basi mkondo wa nyuma kutoka ![](images/image130.png) hadi ![](images/image131.png) hukusanya kwa kujirudia vinyumbuo sehemu:  
![](images/image132.png)  
Kukokotoa vekta kamili ya mwinuko ![](images/image133.png) kuhusiana na idadi yoyote ya vigezo ![](images/image134.png) kunahitaji kizidishi cha kudumu tu cha idadi ya shughuli za mkondo mmoja wa mbele114. Katika mwaka huohuo wa 1970, Broyden, Fletcher, Goldfarb na Shanno walinyumbulisha kwa kujitegemea mbinu ya daraja la pili ya karibu-Newton **BFGS** (Na. 38), na Ivakhnenko alichapisha katika jarida la kimataifa *Automatica* mapitio ya kujipanga-binafsi kwa kubahatisha kwa mitandao ya kina (Na. 39\)115.

## **1971**

**Vikoa:** Foundations Memory  
Mnamo Oktoba 1971 Alexey Ivakhnenko alichapisha katika *IEEE Transactions on Systems, Man, and Cybernetics* makala *"Polynomial Theory of Complex Systems"* (Na. 40\)115, akielezea kwa kina ujenzi na mafunzo ya mtandao wa mbele wa **kina cha safu 8** kwa mbinu ya GMDH yenye uchaguzi wa sifa uliodhibitiwa kwenye sampuli ya uthibitishaji7. Chapisho hili likawa mojawapo ya mifano ya kwanza iliyonukuliwa sana katika fasihi ya kimataifa ya mafunzo ya kiutendaji ya muundo wa kina wa safu nane7.  
Katika mwaka huohuo David Marr alichapisha katika *Philosophical Transactions of the Royal Society B* modeli ya kihisabati ya hipokampasi, *"Simple Memory: A Theory for Archicortex"* (Na. 41\)7. Marr alionyesha kuwa usimbaji mchache wa vekta za pembejeo katika nafasi yenye vipimo vingi, ukiunganishwa na unyumbufu wa ndani wa Hebb na kizingiti cha kuzuia kinachobadilika, unawezesha kuhifadhi idadi kubwa ya mahusiano ya matukio katika mkondo mmoja na kuyarejesha bila kosa kutoka vidokezo vya sehemu — kanuni inayounda msingi wa moduli za kisasa chache za kumbukumbu ya nje na ya kiparameta.

## **1972**

**Vikoa:** Loops Memory  
Mnamo Novemba 1972 Shun'ichi Amari alichapisha katika *IEEE Transactions on Computers* makala *"Learning Patterns and Pattern Sequences by Self-Organizing Nets of Threshold Elements"* (Na. 42), akinyumbulisha, miaka kumi kabla ya chapisho la Hopfield, milinganyo ya uthabiti ya mitandao ya ushirikiano ya kujirudia kipande-kipande (**mtandao wa Amari–Hopfield**) kwa vivutio tuli vyenye matriki linganifu ya uzito pamoja na minyororo ya kimienendo ya mifululizo yenye matriki isiyo linganifu7:  
![](images/image135.png)  
Katika mwaka huohuo wa 1972, Teuvo Kohonen alianzisha kwa kujitegemea kumbukumbu za matriki za uhusiano katika *IEEE Transactions on Computers* (Na. 43\)118, James Anderson alielezea kumbukumbu shirikishi ya kizingiti cha mstari katika *Mathematical Biosciences* (Na. 44), Kaoru Nakano alijenga mfumo wa ushirikiano **Associatron** (Na. 45\)7, na Hugh Wilson na Jack Cowan walinyumbulisha katika *Biophysical Journal* mfumo usio wa mstari wa ODEs kwa makundi ya neva yanayosisimua na kuzuia yaliyounganishwa (![](images/image136.png), Na. 46), wakithibitisha kianalitiki uhusiano kati ya mizunguko ya kikomo ya mitikisiko na histerisisi ya kumbukumbu yenye hali nyingi thabiti119.

## **1973**

**Vikoa:** Encoder Loops  
Mwaka 1973 Christoph von der Malsburg alichapisha katika *Kybernetik* makala *"Self-Organization of Orientation Sensitive Cells in the Striate Cortex"* (Na. 47\)115 — onyesho la kwanza la kompyuta la **ujifunzaji wa ushindani** (*competitive learning*) wa vigunduzi vya sifa za ndani. Akiunganisha msisimko wa masafa mafupi ndani ya gamba, uzuiaji wa pembeni na kanuni ya Hebb pamoja na **uhifadhi wa kanuni ya ![](images/image137.png) ya sinapsi za pembejeo za kila neuroni** (![](images/image138.png)), von der Malsburg alionyesha uundaji wa hiari wa ramani zilizopangwa za nguzo za mwelekeo bila mwalimu.  
Wakati huohuo, Stephen Grossberg alichapisha katika *Studies in Applied Mathematics* uchambuzi mkali wa **mitandao ya kujirudia ya shunting** yenye ujazo wa kuzidisha na uzuiaji wa pembeni wa kugawanya (Na. 48\)109: alithibitisha kuwa ni sifa ya uhamisho ya sigmoidi haswa inayokandamiza kelele ndogo za nyuma na kuhifadhi utofauti linganishi wa ruwaza bila kujaa kadri mwangaza wa jumla wa pembejeo unavyoongezeka bila kikomo — msingi wa kinadharia wa safu za urekebishaji wa kanuni za vichocheo. Hugh Wilson na Jack Cowan walipanua mienendo yao ya makundi hadi nyanja endelevu za neva za gamba na thalamasi (Na. 49\)124.

## **1974**

**Vikoa:** Foundations Optimization Loops  
Mwaka 1974 Paul Werbos alitetea katika Chuo Kikuu cha Harvard tasnifu yake ya udaktari *"Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences"* (Na. 50\)7. Werbos aliunda mbinu ya "mrejesho wa kimienendo" — fomula wazi za uenezaji nyuma wa mnyororo wa vinyumbuo vya chaguo-msingi lengwa kupitia mitandao yoyote ya safu nyingi yenye nodi zisizo za mstari, akiandaa matumizi ya moja kwa moja ya mbinu hiyo kwenye mitandao ya neva mapema miaka ya 1980 115.  
Katika mwaka huohuo mwanafizikia William Little alichapisha katika *Mathematical Biosciences* makala *"The Existence of Persistent States in the Brain"* (Na. 51\)126, iliyoanzisha ulinganifu wa moja kwa moja kati ya fizikia ya takwimu ya **mifumo ya spin ya Ising** na mitandao ya neva ya kujirudia ya nasibu. Akianzisha joto halisi la kelele za sinapsi ![](images/image139.png) na uwezekano wa kilojistiki wa kuwaka kwa neuroni ![](images/image140.png), Little alielezea kumbukumbu ya muda mrefu kama hali kuu zenye usawa za matriki ya mpito ya Markov — msingi wa mashine za Boltzmann na modeli zalishi za kimwendo-joto.

## **1975**

**Vikoa:** Encoder Memory Foundations  
Mwaka 1975 Kunihiko Fukushima aliwasilisha katika *Biological Cybernetics* mtandao wa safu nyingi unaojipanga wenyewe **Cognitron** (Na. 52\)86. Katika Cognitron, nyanja za ndani za upokeaji zinazosisimua na kuzuia ziliunganishwa na uwiano wa kugawanya wa shunting ![](images/image141.png) na uimarishaji wa ushindani wa sinapsi za neuroni hai zaidi pekee katika ujirani; hata hivyo, mtandao bado haukushiriki uzito katika uso mzima na kwa hiyo ulibaki nyeti kwa misogeo ya picha129.  
Sambamba na hilo, kazi tatu za kihistoria zilitoka katika nyanja jirani: James Albus alibuni muundo wa haraka wa uchanganyaji wa ujirani wa kidhibiti cha serebelamu **CMAC** chenye nyanja pana za upokeaji zinazoingiliana (Na. 53\)130; David Sherrington na Scott Kirkpatrick walianzisha katika *Physical Review Letters* modeli inayotatulika ya **SK spin-glass** yenye miunganisho ya nasibu inayobadilisha alama ![](images/image142.png) (Na. 54\)126, ambayo mbinu yake ya kianalitiki ya nakala ikawa msingi wa kukokotoa mabadiliko ya awamu na uwezo wa mitandao ya neva; na John Holland alichapisha monografia *"Adaptation in Natural and Artificial Systems"* (Na. 55), iliyoweka hisabati ya algoriti za kijenetiki.

## **1976**

**Vikoa:** Optimization Loops Foundations  
Mnamo Juni 1976 Seppo Linnainmaa alichapisha katika jarida la kimataifa *BIT Numerical Mathematics* makala ya lugha ya Kiingereza *"Taylor Expansion of the Accumulated Rounding Error"* (Na. 56\)23. Mbali na algoriti kamili za daraja la kwanza na la juu za unyumbulishaji wa nyuma kwenye grafu ya ukokotoaji, Linnainmaa alikuwa wa kwanza kuchambua tatizo la msingi la kumbukumbu la mkondo wa nyuma — hitaji la kuhifadhi hali za kati za shughuli zote na njia za kupunguza matumizi ya kilele cha kumbukumbu — akitangulia mbinu za kisasa za kukokotoa upya vichocheo kwa uchaguzi (**activation / gradient checkpointing**, inayotumika hasa katika mafunzo ya Ring Attention na DeepSeek mHC2).  
Katika mwaka huohuo Stephen Grossberg, katika kazi ya sehemu mbili katika *Biological Cybernetics* (Na. 57\)126, aliunda **mtanziko wa uthabiti–unyumbufu** (*stability–plasticity dilemma*: jinsi ya kufunza zaidi mtandao kwenye madarasa mapya bila uharibifu wa janga wa uwakilishi uliojifunzwa awali) na kupendekeza utaratibu wa uchujaji wa mwangwi wa sifa za chini-kwenda-juu kwa matarajio ya juu-kwenda-chini (**Adaptive Resonance Theory, ART**), huku David Willshaw na Christoph von der Malsburg wakijenga modeli ya sinapsi ya kujipanga-binafsi kwa mielekeo endelevu ya kitopografia ya retina (Na. 58).

## **1977**

**Vikoa:** Loops Memory Optimization  
Mwaka 1977 James Anderson, Jack Silverstein, Stephen Ritz na Randall Jones walichapisha katika *Psychological Review* modeli isiyo ya mstari ya kujirudia ya kumbukumbu ya kategoria **Brain-State-in-a-Box (BSB)** (Na. 59\)122, ambayo inafunga njia ya mrejesho chanya ndani ya kuta za kiubu-kuu cha kitengo ![](images/image143.png):  
![](images/image144.png)  
Matriki linganifu ya muunganisho wa Hebb ![](images/image145.png) hukuza mielekeo kando ya vekta kuu za kipekee hadi hali itulie kwenye kona ya kiubu-kuu inayolingana na mfano-asili halisi kipande-kipande wa kumbukumbu. Katika mwaka huohuo Shun'ichi Amari alichapisha nadharia kuu ya kihisabati ya misisimko iliyojikita mahali ("matuta" ya kumbukumbu ya kazi) katika nyanja endelevu za neva zenye uzuiaji wa pembeni (Na. 60\)124, Teuvo Kohonen alitoa monografia *"Associative Memory"* (Na. 61), na Arthur Dempster, Nan Laird na Donald Rubin walirasimisha katika *JRSS-B* **algoriti ya EM** ya kukuza uwezekano katika modeli zenye vigezo vilivyofichika kupitia mpaka wa mabadiliko wa Jensen (Na. 62\) — msingi wa kianalitiki wa kufunza MoE na visimbaji-visimbuzi vya mabadiliko.

## **1978**

**Vikoa:** Memory Loops Foundations  
Mwaka 1978 William Little na Gordon Shaw walichapisha katika *Mathematical Biosciences* kazi *"Analytic Study of the Memory Storage Capacity of a Neural Network"* (Na. 63\)127. Kwa kutatua kianalitiki modeli iliyofanywa ya mstari ya mtandao wa neva wa nasibu wenye miunganisho nyumbufu, waandishi walionyesha kwa ukali kuwa uwezo wa taarifa wa kumbukumbu iliyosambazwa ya neva hupanuka kwa uwiano na **idadi ya sinapsi** ![](images/image146.png), na si idadi ya neuroni ![](images/image114.png)127. Katika uhandisi wa kisasa, ni kanuni hiihii haswa inayoeleza kwa nini kuhifadhi ukweli wa ulimwengu kunahitaji kukuza jumla ya idadi ya vigezo vya uzito hadi mamia ya mabilioni na matrilioni katika miundo michache ya MoE, hata wakati kikundi kidogo hai cha neuroni kinatosha kuchakata tokeni moja.  
Katika mwaka huohuo Gideon Schwarz alianzisha katika *Annals of Statistics* kigezo cha taarifa cha Bayes **BIC** cha kuchagua kipimo cha modeli za kiparameta (Na. 64), Stephen Grossberg aliwasilisha nadharia ya kugawanya mifululizo kwa vikundi vya kihierarkia katika kumbukumbu ya kazi (Na. 65\)109, na Kunihiko Fukushima aliboresha kanuni ya sinapsi ya aina ya mraba wa wastani kwa kujifunza-binafsi kwa kina bila usimamizi (Na. 66\)129.

## **1979**

**Vikoa:** Encoder Foundations  
Mnamo Oktoba 1979 Kunihiko Fukushima alichapisha katika jarida la Kijapani *Transactions of the IECE of Japan* (juz. J62-A, Na. 10, uk. 658–665) makala ya kwanza kuhusu muundo wa **Neocognitron** — mtandao wa kwanza wa kina wa mkunjo (*convolutional neural network*) usioathiriwa na misogeo ya nafasi ya ruwaza za pembejeo (Na. 67\)7. Akihamasishwa na ugunduzi wa Hubel na Wiesel, Fukushima alipanga mtandao kama mfuatano wa hatua nyingi wa jozi za safu za aina mbili: nyuso za **seli za ![](images/image74.png)**, ambapo neuroni zote za uso mmoja zina *uzito wa pamoja ulio sawa kabisa* (*weight sharing*) na kuchimbua sifa ya ndani katika kila nukta ya uwanja wa vipimo viwili (shughuli ya mkunjo wa 2D na kirekebishaji cha ReLU), na nyuso za **seli za ![](images/image147.png)**, ambazo hujumuisha majibu ya ujirani wa ndani wa seli za ![](images/image74.png) kwa kupunguza ubora (shughuli ya ujumuishaji wa nafasi, *spatial pooling*), ambapo kosa la msogeo linalokubalika hujikusanya taratibu kutoka safu hadi safu bila kupoteza jiometri ya pamoja ya maelezo87. Katika mwaka huohuo Leon Cooper, F. Liberman na Erkki Oja walichapisha katika *Biological Cybernetics* modeli ya sinapsi ya uundaji wa uchaguzi wa neuroni katika gamba la kuona (Na. 68).

## **1980**

**Vikoa:** Encoder Optimization  
Mnamo Aprili 1980 chapisho maarufu la lugha ya Kiingereza la Kunihiko Fukushima, *"Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position"* (Na. 69\)86, lilitoka katika *Biological Cybernetics* (juz. 36, uk. 193–202), likifanya utaratibu wa mkunjo–ujumuishaji ujulikane kwa jumuiya nzima ya ulimwengu. Jibu la seli ya ![](images/image74.png) katika nafasi ![](images/image148.png) ya uso wa sifa ![](images/image2.png) wa safu ![](images/image19.png), chini ya uzuiaji wa kugawanya kwa shughuli ya mzizi wa wastani wa mraba ![](images/image149.png) katika dirisha la ndani ![](images/image150.png), lilitolewa na mlinganyo:  
![](images/image151.png)  
Hivyo topolojia nzima ya kimuundo ya mitandao ya kina ya kuona — mikunjo ya 2D ya chaneli nyingi yenye ushiriki wa uzito, urekebishaji ![](images/image152.png), urekebishaji wa kanuni wa ndani wa mzizi wa wastani wa mraba na ujumuishaji wa nafasi — ilikuwa imejengwa kikamilifu, ikisubiri tu kubadilishwa kwa kanuni za ndani za kujipanga-binafsi kwa kushuka kwa mwinuko wa kimataifa87. Katika mwaka huohuo Stephen Grossberg alichapisha katika *Psychological Review* makala ya muhtasari kuhusu misimbo ya utambuzi ya mwangwi (Na. 70), na Walter Baur na Volker Strassen walithibitisha nadharia maarufu ya ugumu wa kialjebra (Nadharia ya Baur–Strassen, Na. 71): kukokotoa mwinuko wa chaguo-msingi chochote cha uwiano cha vigezo vingi kwenye saketi ya hesabu kunahitaji angalau mara tano tu ya idadi ya shughuli zinazohitajika kukokotoa chaguo-msingi chenyewe114.

## **1981**

**Vikoa:** Memory Loops Optimization  
Mwaka 1981 Geoffrey Hinton na James Anderson walitoa monografia ya pamoja ya kiprogramu *"Parallel Models of Associative Memory"* (Na. 72\)140, iliyohalalisha mpito kutoka nodi za kiishara za eneo moja ("dhana moja — seli moja") kwenda **uwakilishi mzito wa vekta uliosambazwa** (*distributed vector representations*), ambapo kila dhana inasimbwa na ruwaza ya shughuli ya vipengele vingi, ikitoa ujumlishaji wa kiotomatiki kwa mfanano wa sifa ndogo. Katika mwaka huohuo James McClelland na David Rumelhart waliwasilisha katika *Psychological Review* **modeli ya kichocheo shirikishi** ya utambuzi wa herufi na maneno yenye mrejesho wa pande mbili baina ya safu (Na. 73), na Andrew Barto, Richard Sutton na Peter Brouwer walichapisha katika *Biological Cybernetics* modeli ya **mtandao wa utafutaji wa ushirikiano** (Na. 74), ikiunganisha uzalishaji wa nasibu wa vitendo na kujifunza kutoka ishara ya skela ya uimarishaji — mtangulizi wa moja kwa moja wa mbinu za mwinuko za ujifunzaji wa uimarishaji.

## **1982**

**Vikoa:** Loops Memory Encoder Foundations  
Mnamo Aprili 1982 John Hopfield alichapisha katika *PNAS* makala maarufu *"Neural Networks and Physical Systems with Emergent Collective Computational Abilities"* (Na. 75\)124. Kwa kuupa mtandao wa kujirudia wa jozi mbili ![](images/image153.png) wenye matriki linganifu ya uzito ![](images/image154.png) (![](images/image155.png)) **chaguo-msingi wazi la kimaumbile la nishati la Lyapunov**:  
![](images/image156.png)  
Hopfield alithibitisha kutoongezeka kwa mfululizo kwa nishati (![](images/image157.png)) chini ya usasishaji usio wa pamoja wa kizingiti ![](images/image158.png) na mlingano kuelekea vima vya chini vya ndani — vivutio vya kumbukumbu vinavyofikiwa kwa maudhui (uwezo wa toleo la kawaida la jozi mbili ni takriban ruwaza ![](images/image159.png) zisizo na uhusiano, ilhali mitandao ya kisasa ya kipeo ya Hopfield ya 2016–2020 ina uwezo wa kipeo na inalingana na umakini wa softmax wa transfoma142).  
Katika mwaka huohuo wa 1982 Paul Werbos katika mkutano wa IFIP kwa mara ya kwanza alichapisha wazi matumizi ya uenezaji nyuma moja kwa moja kwenye mitandao ya neva bandia (Na. 76\)7; Teuvo Kohonen alibuni **ramani za sifa za kitopografia zinazojipanga zenyewe (SOM)** (Na. 77); Erkki Oja alinyumbulisha kanuni ya ndani ya unyumbufu iliyosawazishwa ![](images/image160.png) (**kanuni ya Oja**, Na. 78), inayochimbua vekta kuu ya kipekee ya matriki ya kovariansi ya data (PCA ya neva); Bienenstock, Cooper na Munro walipendekeza kanuni isiyo ya mstari ya marekebisho ya sinapsi yenye kizingiti kinachoteleza, **BCM** (Na. 79); na kitabu cha msingi cha David Marr *"Vision"* (Na. 80) kilitoka baada ya kifo chake.

## **1983**

**Vikoa:** Optimization Loops  
Mwaka 1983 Yurii Evgenievich Nesterov alichapisha katika *Doklady Akademii Nauk SSSR* (*Soviet Mathematics Doklady*, 27(2), 372–376) mbinu bora ya kupunguza chaguo-msingi laini mbonyeo yenye kasi ya mlingano ![](images/image161.png) — **mbinu ya mwinuko ulioharakishwa ya Nesterov (NAG)** (Na. 81\)143:  
![](images/image162.png)  
Kukokotoa mwinuko katika nukta ya mbele ya kasi ![](images/image163.png) kulitoa marekebisho ya njia kwenye kona kali za uso wa hasara na kuwa kiwango katika marekebisho ya kisasa ya SGD, katika NAdam na katika momenti iliyowekwa ulalo ya Muon. Katika toleo la Mei la *Science*, Scott Kirkpatrick, Charles Gelatt na Mario Vecchi waliwasilisha uboreshaji wa kimataifa wa nasibu kwa mbinu ya **Simulated Annealing** yenye uwezekano wa mpito wa Metropolis ![](images/image164.png) (Na. 82\)144, na Andrew Barto, Richard Sutton na Charles Anderson walichapisha katika *IEEE TSMC* muundo wa neva wa **Actor–Critic** kwenye kazi ya kusawazisha fito (pendulum iliyogeuzwa) (Na. 83\)144.

## **1984**

**Vikoa:** Foundations Loops Diffusion  
Mnamo Novemba 1984 Leslie Valiant alichapisha katika *Communications of the ACM* makala *"A Theory of the Learnable"* (Na. 84\)146, iliyoweka msingi mkali wa kiukokotoaji na kitakwimu wa **ujifunzaji unaokaribia usahihi kwa uwezekano (PAC Learning)**: urasimishaji wa ugumu wa sampuli na ukokotoaji wa kufikia kosa la ujumlishaji ![](images/image165.png) kwa uhakika ![](images/image166.png). Katika mwaka huohuo John Hopfield alipanua modeli yake hadi saketi endelevu za kimienendo zenye sigmoidi laini yenye mwelekeo mmoja ![](images/image167.png) na kiutendaji endelevu cha Lyapunov (Na. 85), ndugu Stuart na Donald Geman walianzisha katika *IEEE TPAMI* **Sampuli ya Gibbs (Gibbs Sampling)** kwenye nyanja za nasibu za Markov zenye usambazaji wa Gibbs ![](images/image168.png) kwa urejeshaji wa Bayes wa picha zenye kelele (Na. 86), na Teuvo Kohonen alitoa monografia iliyopanuliwa *"Self-Organization and Associative Memory"* (Na. 87).

## **1985**

**Vikoa:** Foundations Memory Diffusion  
Mwaka 1985 David Ackley, Geoffrey Hinton na Terrence Sejnowski walichapisha katika *Cognitive Science* algoriti ya mafunzo ya **mashine za Boltzmann** (Na. 88\)146 — mitandao ya nasibu inayotegemea nishati yenye *vigezo vilivyofichika* ![](images/image169.png), ikiunda usambazaji wa vekta zinazoonekana ![](images/image170.png) kwa kujumuisha pembeni ![](images/image171.png). Mwinuko wa mchepuko wa Kullback–Leibler kuhusiana na uzito linganifu ![](images/image172.png) ulipunguzwa hadi tofauti ya mahusiano ya jozi katika hali mbili za kimwendo-joto:  
![](images/image173.png)  
Ingawa upoaji mrefu wa MCMC uliweka kikomo kwa ukubwa wa mashine za Boltzmann zilizounganishwa kikamilifu, hili lilikuwa onyesho la kwanza kali kinadharia la kujifunza uwakilishi mzito wa kina katika mitandao zalishi150. Katika mwaka huohuo wa 1985 Yann LeCun katika mkutano wa *Cognitiva 85* mjini Paris (Na. 89\) na David Parker katika ripoti ya MIT, *"Learning-Logic"* (Na. 90\), walichapisha kwa kujitegemea mipango ya uenezaji nyuma wa mwinuko kwa mitandao ya safu nyingi, na David Rumelhart na David Zipser walipanga kimfumo uundaji wa makundi wa sifa wa ushindani (Na. 91).

## **1986**

**Vikoa:** Foundations Loops Optimization  
Mnamo Oktoba 1986 David Rumelhart, Geoffrey Hinton na Ronald Williams walichapisha katika *Nature* makala maarufu *"Learning Representations by Back-Propagating Errors"* (Na. 92), sambamba na kutoka kwa kazi ya msingi ya juzuu mbili ya kundi la PDP, *"Parallel Distributed Processing"* (MIT Press, Na. 93\)7. Waandishi walionyesha kuwa *multilayer perceptron* (MLP) yenye vichochezi laini ![](images/image174.png), ikifunzwa kwa uenezaji wa kujirudia wa vekta ya unyeti:  
![](images/image175.png)  
huunda uwakilishi wa kisemantiki usio sahili katika safu za kati na kutatua viarifu visivyotenganishwa kimstari151. Katika toleo hilohilo la PDP Paul Smolensky alianzisha mtandao wa nishati wa pande mbili bila miunganisho ndani ya safu, **Harmonium** — ulio sawa kihisabati na **mashine iliyofungiwa ya Boltzmann (RBM)** yenye ubashiri halisi wa masharti wa hatua moja ![](images/image176.png) (Na. 94); Michael Jordan alipendekeza mtandao wa kujirudia wenye mrejesho kutoka pato kwenda vekta ya hali ya muktadha ![](images/image177.png) (**Jordan RNN**, Na. 95); na Terrence Sejnowski na Charles Rosenberg walionyesha kisanisi cha unukuzi wa kifonimu wa maandishi ya Kiingereza **NETtalk** (Na. 96).

## **1987**

**Vikoa:** STT Loops Encoder  
Mwaka 1987 Alexander Waibel, Toshiyuki Hanazawa, Geoffrey Hinton, Kiyohiro Shikano na Kevin Lang walibuni **Time-Delay Neural Network (TDNN)** kwa kutambua fonimu za usemi (Na. 97\)87 — mtandao wa kwanza wa mkunjo wa kipimo kimoja kando ya mhimili wa muda wenye uzito wa pamoja, usioathiriwa na misogeo ya fomanti za sauti na unaofunzwa kwa uenezaji nyuma. Katika mwaka huohuo Geoffrey Hinton na David Plaut walichapisha kazi *"Using Fast Weights to Deblur Old Memories"* (Na. 98\)45, wakiipa kila muunganisho jozi ya uzito wa polepole wa muda mrefu na uzito wa kimuktadha unaofifia haraka (**Fast Weights**) — chanzo cha moja kwa moja cha kidhana cha safu za kisasa za umakini wa mstari na mafunzo wakati wa majaribio (TTT na Titans). Sambamba na hilo Dana Ballard katika mkutano wa AAAI alipendekeza mafunzo ya awali ya kimoduli ya safu-kwa-safu ya mifumo ya kina kwa **rundo la visimbaji-visimbuzi (*stack of autoencoders*)** (Na. 99), Gail Carpenter na Stephen Grossberg walirasimisha muundo wa mwangwi unaobadilika **ART 1** (Na. 100\)110, na Fernando Pineda alinyumbulisha katika *Physical Review Letters* uenezaji nyuma endelevu wa miinuko kwa nukta tuli za vivutio vya kujirudia ![](images/image178.png) (**Recurrent Backpropagation**, Na. 101\) — mtangulizi wa kianalitiki wa mitandao ya usawa DEQ.

## **1988**

**Vikoa:** Encoder Optimization Loops  
Mwaka 1988 Wei Zhang na waandishi wenza walichapisha **mtandao wa kwanza wa neva wa mkunjo wa vipimo viwili usioathiriwa na msogeo (Shift-Invariant 2D CNN)** kwa utambuzi wa herufi, ukifunzwa moja kwa moja kwa mbinu ya uenezaji nyuma (Na. 102\)20. David Broomhead na David Lowe walianzisha katika *Complex Systems* **mitandao ya chaguo-msingi za msingi wa miale (RBF Networks)** ![](images/image179.png) (Na. 103). Katika nadharia ya ujifunzaji, Richard Sutton alichapisha katika jarida la *Machine Learning* kazi ya msingi kuhusu **ujifunzaji wa tofauti ya muda TD(![](images/image180.png))** (Na. 104\)152, unaosasisha vigezo vya kibashiri kwa baki la Bellman ![](images/image181.png) kabla ya mwisho wa kipindi. Wakati huohuo Hervé Bourlard na Yves Kamp walithibitisha kuwa kisimbaji-kisimbuzi cha mstari chenye kizuizi chembamba cha kipimo ![](images/image182.png) hujifunza kielekezaji cha ulalo kwenda nafasi-ndogo kuu za kipekee za SVD (Na. 105), na Bart Kosko alianzisha kumbukumbu ya ushirikiano tofauti ya pande mbili **BAM** (Na. 106).

## **1989**

**Vikoa:** Encoder Foundations Optimization Loops  
Mwaka 1989 Yann LeCun, Bernhard Boser, John Denker, Donnie Henderson, Richard Howard, Wayne Hubbard na Lawrence Jackel walichapisha katika *Neural Computation* makala *"Backpropagation Applied to Handwritten Zip Code Recognition"* (Na. 107\)87, wakifunza mtandao wa kina wa mkunjo wenye vichujio vya pamoja vya 5×5 na upunguzaji wa sampuli (hatua 2\) moja kwa moja kwenye pikseli zilizosawazishwa za misimbo ya posta iliyoandikwa kwa mkono ya USPS na kuonyesha uboreshaji mkubwa wa ujumlishaji kutokana na ushiriki wa uzito katika nafasi. Katika mwaka huohuo George Cybenko (Na. 108\) na, kwa kujitegemea, Kurt Hornik, Maxwell Stinchcombe na Halbert White (Na. 109\) walithibitisha **nadharia ya ukadiriaji wa jumla (*universal approximation theorem*)** kwa chaguo-msingi endelevu kwenye seti fupi kwa *perceptrons* za safu mbili zenye kichochezi kisicho cha polinomiali. Mwaka pia uliandamwa na algoriti ya mafunzo ya mtandaoni kwa mitandao ya kujirudia **RTRL** ya Ronald Williams na David Zipser (Na. 110), uundaji wa **Q-learning** katika tasnifu ya Christopher Watkins (Na. 111), mbinu ya kumbukumbu yenye kikomo **L-BFGS** ya Dong Liu na Jorge Nocedal (Na. 112\)153 na tafsiri ya kiuwezekano ya chaguo-msingi la **Softmax** ya John Bridle (Na. 113).

## **1990**

**Vikoa:** Loops Optimization Foundations  
Mwaka 1990 Jeffrey Elman alichapisha katika *Cognitive Science* makala *"Finding Structure in Time"* (Na. 114\)154, iliyofanya **mtandao sahili wa kujirudia (Simple RNN / Elman Network)** ![](images/image183.png) kuwa zana ya msingi ya kuunda modeli za mifululizo na kuonyesha kuibuka kwa hiari kwa makundi ya kisintaksia-kisemantiki katika nafasi iliyofichika wakati wa kubashiri neno linalofuata. Paul Werbos katika *Proceedings of the IEEE* aliweka uundaji wa jumla wa **uenezaji nyuma kupitia muda (BPTT)** kwa ukunjaji wa hatua kwa hatua wa grafu (Na. 115). Katika mkutano wa NIPS Yann LeCun, John Denker na Sara Solla waliwasilisha mbinu ya upunguzaji mchache wa uzito wa daraja la pili **Optimal Brain Damage (OBD)** inayotegemea ulalo wa Hessian ![](images/image184.png) (Na. 116\) — mtangulizi wa moja kwa moja wa algoriti za kisasa za ubanaji wa LLM. Sambamba na hilo Jürgen Schmidhuber alipendekeza mchezo wa minimax wa mitandao miwili ndani ya **udadisi bandia wa kiushindani** (Na. 117\)7, na Lars Hansen na Peter Salamon walithibitisha kupunguzwa kwa mtawanyiko wa kosa katika **mikusanyiko ya mitandao ya neva** (Na. 118).

## **1991**

**Vikoa:** MoE Loops Attention/LLM Foundations  
Mwaka 1991 mifumo mitatu ya msingi iliwekwa ambayo inaamua usanifu wa modeli kinara za 2024–2027. Robert Jacobs, Michael Jordan, Steven Nowlan na Geoffrey Hinton walichapisha katika *Neural Computation* makala *"Adaptive Mixtures of Local Experts"* (**MoE ya kwanza**, Na. 119\)156. Wakibadilisha wastani wa kosa la mraba na ukuzaji wa logi ya uwezekano wa mchanganyiko wa Gaussian unaoongozwa na mtandao wa malango ![](images/image185.png):  
![](images/image186.png)  
waandishi walifanikisha utaalamu wa kiushindani wa wataalamu ![](images/image187.png) katika maeneo tofauti ya nafasi ya pembejeo, kwa kuwa mwinuko hupokelewa zaidi na mtaalamu mwenye uwajibikaji mkubwa zaidi wa baadae kwa mfano huo.  
Mnamo Juni ya mwaka huohuo wa 1991 Sepp Hochreiter alitetea, chini ya usimamizi wa Jürgen Schmidhuber, tasnifu ya diploma (Na. 120\)7, akitoa kwa mara ya kwanza uchambuzi mkali wa **kutoweka na kulipuka kwa miinuko** katika mitandao ya kina na ya kujirudia kupitia bidhaa ya Jacobian ![](images/image188.png). Na katika majira ya kuchipua ya 1991 Schmidhuber alipendekeza muundo wa **Fast Weight Programmers** (Na. 121; chapisho la jarida 1992\)7, ambapo mtandao wa polepole huzalisha kwa kubadilika vekta za ufunguo na thamani kwa uandishi wa nyongeza juu ya matriki ya uzito wa haraka ![](images/image189.png) na kwa usomaji ![](images/image190.png) — muundo unaolingana kihisabati na umakini-binafsi wa mstari usiosawazishwa22. Mwaka ulikamilishwa na visimbaji-visimbuzi visivyo vya mstari vya safu tano vya Mark Kramer (Na. 122\) na kitabu maarufu cha kiada kuhusu mekaniki ya takwimu ya mitandao ya neva cha Hertz, Krogh na Palmer (Na. 123).

## **1992**

**Vikoa:** Optimization Loops Foundations  
Mwaka 1992 Ronald Williams alichapisha katika *Machine Learning* kikadiriaji cha mwinuko wa sera **REINFORCE** chenye msingi uliotolewa ![](images/image191.png) kwa kupunguza mtawanyiko (Na. 124):  
![](images/image192.png)  
ambacho kikawa msingi wa moja kwa moja wa uboreshaji wa modeli za lugha za kufikiri kwa mbinu za PPO na GRPO53. Wakati huohuo Jürgen Schmidhuber alianzisha katika *Neural Computation* **kibana-historia cha neva (*neural history compressor*)** (Na. 125\)22 — mafunzo ya awali yanayojisimamia ya kihierarkia ya RNNs yanayopitisha kwenye ngazi ya juu tokeni zisizotabirika ("za kushangaza") pekee, ikifuatiwa na ubanaji ("unyonyaji maarifa") wa mwalimu mwenye kina kwenda mtandao mdogo wa mwanafunzi7. Boris Polyak na Anatoli Juditsky walithibitisha ubora wa kiusawazishaji wa **kuchukua wastani wa njia ya uzito ya SGD** ![](images/image193.png) (Na. 126\) — msingi wa kinadharia wa malengo ya EMA katika DINO, JEPA na mtawanyiko; Anders Krogh na John Hertz walihalalisha udhibiti kwa kupungua kwa uzito (**Weight Decay**, Na. 127); na Boser, Guyon na Vapnik waliunganisha ukingo wa uso wa utenganishaji na hila ya kiini katika COLT (Na. 128).

## **1993**

**Vikoa:** Encoder Foundations Optimization  
Mwaka 1993 Jane Bromley, Isabelle Guyon, Yann LeCun na waandishi wenza waliwasilisha katika NIPS **mitandao ya neva pacha (Siamese Networks)** (Na. 129): minara miwili ya mkunjo inayofanana yenye uzito wa pamoja hupanga jozi ya pembejeo katika nafasi moja ya kipimo cha ukaribu wa kosaini — mfumo unaounda msingi wa visimbaji vyote vya kisasa vya ulinganisho (CLIP, SigLIP, utafutaji mzito). Katika mkutano wa COLT Geoffrey Hinton na Drew van Camp waliunda kanuni ya urefu mdogo zaidi wa maelezo ya uzito kupitia kupunguza nishati huru ya mabadiliko ![](images/image194.png) (**ubashiri wa Bayes wa mabadiliko katika mitandao ya neva**, Na. 130), iliyotangulia kiutendaji cha ELBO. Katika mwaka huohuo Andrew Barron alithibitisha kuwa kasi ya ukadiriaji ![](images/image195.png) ya mtandao wa safu mbili haitegemei kipimo cha nafasi ![](images/image104.png) kwa chaguo-msingi zenye kanuni iliyofungwa ya spektra ya Fourier (Na. 131), na Babak Hassibi na David Stork walipanua upunguzaji wa Hessian hadi **Optimal Brain Surgeon (OBS)** kamili isiyo ya ulalo (Na. 132\) — msingi wa kihisabati wa vikadiriaji vya kisasa vya uzito wa LLM (GPTQ).

## **1994**

**Vikoa:** Loops MoE Optimization  
Mwaka 1994 Yoshua Bengio, Patrice Simard na Paolo Frasconi walichapisha katika *IEEE Transactions on Neural Networks* nadharia kali *"Learning Long-Term Dependencies with Gradient Descent is Difficult"* (Na. 133), wakithibitisha mgongano wa msingi wa mifumo ya kimienendo isiyo ya mstari: uhifadhi imara dhidi ya kelele wa biti katika kivutio cha kihipaboli unahitaji thamani za kipekee za Jacobian ![](images/image196.png), jambo linalosababisha kiotomatiki kupungua kwa kipeo kwa mwinuko wa kosa baada ya muda. Katika mwaka huohuo Michael Jordan na Robert Jacobs walipanua mchanganyiko wa wataalamu hadi **mchanganyiko wa kihierarkia wa wataalamu (HME)** wenye muundo wa mti kwa mafunzo ya haraka ya EM (Na. 134), Barak Pearlmutter alinyumbulisha kiendeshaji cha kinyumbuo ![](images/image197.png) kwa uzidishaji halisi wa Hessian na vekta katika shughuli ![](images/image198.png) bila kuhifadhi matriki ya vinyumbuo vya pili (Na. 135), na toleo la kwanza la kozi ya msingi ya Simon Haykin *"Neural Networks: A Comprehensive Foundation"* (Na. 136) lilitoka.

## **1995**

**Vikoa:** Foundations Diffusion Encoder  
Mnamo Mei 1995 Geoffrey Hinton, Peter Dayan, Brendan Frey na Radford Neal walichapisha katika *Science* muundo wa **mashine ya Helmholtz** na algoriti ya awamu mbili ya **Wake–Sleep** (Na. 137), wakioanisha modeli zalishi yenye mwelekeo ![](images/image199.png) na mtandao wa haraka wa ubashiri wa utambuzi ![](images/image200.png) — mtangulizi wa moja kwa moja wa kimuundo wa kisimbaji-kisimbuzi cha mabadiliko. Anthony Bell na Terrence Sejnowski walibuni algoriti ya kutenganisha ishara bila kujua chanzo **InfoMax ICA** kwa kukuza entropia ya pato lisilo la mstari (Na. 138); Corinna Cortes na Vladimir Vapnik walianzisha kiainishaji chenye ukingo laini **Support-Vector Networks** (Na. 139\)149; Yann LeCun na Yoshua Bengio walipanga kimfumo miundo ya mkunjo ya 1D/2D kwa usemi na picha (Na. 140); na Christopher Bishop alitoa monografia maarufu *"Neural Networks for Pattern Recognition"* (Oxford University Press, Na. 141\)88, iliyoimarisha mtazamo wa Bayes na uwezekano wa chaguo-msingi za hasara na udhibiti.

## **1996**

**Vikoa:** Encoder Foundations Loops  
Mnamo Juni 1996 Bruno Olshausen na David Field walionyesha katika jarida la *Nature* (*"Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images"*, Na. 142) kuwa kupunguza mraba wa kosa la ujenzi upya wa picha asilia kwa kamusi iliyojaa kupita kiasi na adhabu ya uchache wa ![](images/image137.png) ![](images/image201.png) huunda kwa hiari mawimbi madogo ya Gabor yenye mwelekeo na eneo maalum — msingi wa kihisabati wa usimbaji mchache pamoja na Sparse Autoencoders (SAE) za kisasa kwa utafsirika wa LLM. Katika mwaka huohuo Radford Neal katika monografia *"Bayesian Learning for Neural Networks"* (Na. 143\) alithibitisha mlingano wa mitandao ya neva iliyoanzishwa nasibu ya upana usio na kikomo (![](images/image202.png)) kuelekea **michakato ya Gaussian (NNGP)**, Christoph Goller na Andreas Küchler walianzisha uenezaji nyuma kupitia grafu zisizo na mizunguko na miti ya sintaksia (Na. 144), na kitabu cha Brian Ripley *"Pattern Recognition and Neural Networks"* (Na. 145) kilitoka.

## **1997**

**Vikoa:** Loops Memory Optimization  
Mnamo Novemba 1997 Sepp Hochreiter na Jürgen Schmidhuber walichapisha katika *Neural Computation* muundo wa **Long Short-Term Memory (LSTM)** (Na. 146\)7. Ili kushinda kutoweka kwa miinuko, waandishi walibadilisha mageuzi yasiyo ya mstari yanayobana hali kwa **Constant Error Carousel (CEC)** ya mstari ![](images/image203.png) yenye Jacobian ya kitengo baada ya muda, wakilinda uandishi na usomaji kwa malango ya kuzidisha ya pembejeo (![](images/image204.png)) na pato (![](images/image205.png)):  
![](images/image206.png)  
Katika mwaka huohuo wa 1997 Mike Schuster na Kuldip Paliwal walibuni katika *IEEE TSP* **mitandao ya kujirudia ya pande mbili (BiRNN)** (Na. 147), wakiunganisha ukunjaji wa muda wa mbele na nyuma kwa usimbaji kamili wa kimuktadha; Hochreiter na Schmidhuber walianzisha kigezo cha kutafuta **vima tambarare vya chini (Flat Minima)** vyenye mkunjo mdogo wa Hessian ili kuboresha ujumlishaji (Na. 148); na Yoav Freund na Robert Schapire walichapisha algoriti ya uimarishaji yenye uzito **AdaBoost** (Na. 149).

## **1998**

**Vikoa:** Encoder Optimization Foundations  
Mnamo Novemba 1998 Yann LeCun, Léon Bottou, Yoshua Bengio na Patrick Haffner walichapisha katika *Proceedings of the IEEE* makala kubwa *"Gradient-Based Learning Applied to Document Recognition"* (Na. 150), wakiweka mtandao rejea wa mkunjo wa safu 7 **LeNet-5** (kosa la 0.8% kwenye seti ya data ya MNIST) na **mitandao ya transfoma ya grafu (GTN)** inayofunzwa kimataifa kwa kusoma nyaraka zenye herufi nyingi bila mgawanyo wa awali, ikikamilishwa na mwongozo wa kiutendaji wa skela ya vichocheo na uanzishaji *"Efficient BackProp"* (Na. 151). Wakati huohuo Shun'ichi Amari alinyumbulisha katika *Neural Computation* **mwinuko asilia (Natural Gradient)** ![](images/image207.png) katika kipimo cha Riemann cha matriki ya taarifa ya Fisher ![](images/image208.png) (Na. 152\)159 — msingi usiotegemea uparameta wa algoriti za daraja la pili K-FAC, Shampoo, SOAP na wa maeneo ya uaminifu ya PPO160. Katika mwaka huohuo monografia maarufu za Richard Sutton na Andrew Barto kuhusu ujifunzaji wa uimarishaji (Na. 153\)152 na ya Vladimir Vapnik, *"Statistical Learning Theory"* (Na. 154\)99, zilitoka.

## **1999**

**Vikoa:** Loops Memory Foundations  
Katika mitiririko endelevu bila alama za kuweka upya, seli ya kumbukumbu ya mstari ![](images/image209.png) ya LSTM asili ya 1997 ilijaa bila kikomo. Felix Gers, Jürgen Schmidhuber na Fred Cummins walitatua tatizo hili katika mkutano wa ICANN 1999 (Na. 155\)155 kwa kuanzisha **lango la kuzidisha la kusahau (Forget Gate)** ![](images/image210.png), lililoruhusu seli kufuta kwa kubadilika hali iliyopitwa na wakati. Kwa namna ya kushangaza, mpito kutoka DeltaNet ya mstari kwenda **Gated DeltaNet** na **KDA** mwaka 2024–2025 ulirudia wazo hilohilo haswa la kihisabati la kuanzisha kipengele cha upunguzaji kinachotegemea pembejeo ![](images/image211.png) mbele ya kumbukumbu ya matriki24. Katika mwaka huohuo Daniel Lee na Sebastian Seung walichapisha katika *Nature* **ufafanuzi wa matriki usio hasi (NMF)** (Na. 156), wakionyesha kuwa kuzuia utoaji baina ya sifa wakati ![](images/image212.png) huchimbua vipengele vya nyongeza vinavyoweza kutafsiriwa (kanuni iliyohamishwa mwaka 2025 kwenda mielekeo isiyo hasi ![](images/image213.png) ya muundo wa DeepSeek **mHC**2), na Ning Qian alitoa uchambuzi halisi wa spektra wa momenti katika kushuka kwa mwinuko (Na. 157).

## **2000**

**Vikoa:** Loops Memory Foundations  
Mwaka 2000 Gers, Schmidhuber na Cummins walichapisha toleo kamili la jarida la **LSTM yenye lango la kusahau** katika *Neural Computation* (Na. 158\) na kulikamilisha kwa **miunganisho ya kuchungulia (Peephole Connections)** kutoka hali ya seli ![](images/image214.png) moja kwa moja kwenda kwenye malango kwa uhesabuji sahihi wa vipindi vya muda (Na. 159):  
![](images/image215.png)  
Katika mkutano wa NIPS 2000 Charles Dugas, Yoshua Bengio na waandishi wenza walianzisha chaguo-msingi laini la kichochezi chanya kabisa **Softplus** ![](images/image216.png) (Na. 160\)161, kinyumbuo kinyume cha sigmoidi ya kilojistiki, ambacho katika SSMs za kisasa (Mamba-1/2/3) na mitandao ya delta ndicho kiparameta cha kawaida cha hatua ya ugawaji ![](images/image217.png)24. Wakati huohuo jarida la *Science* lilichapisha algoriti za kijiometri za kukunjua nyuso za data zisizo za mstari, **Isomap** ya Tenenbaum et al. (Na. 161\) na **LLE** ya Roweis na Saul (Na. 162).

## **2001**

**Vikoa:** Loops Encoder Foundations  
Mwaka 2001 Herbert Jaeger aliwasilisha dhana ya ukokotoaji wa hifadhi (*reservoir computing*) katika ripoti kuhusu **Echo State Networks (ESN)** (Na. 163): hifadhi kubwa tuli ya kujirudia yenye kipenyo cha spektra ![](images/image218.png) inaelekeza historia ya pembejeo isivyo mstari katika hali yenye vipimo vingi ![](images/image219.png), ambapo juu yake matriki ya usomaji wa pato pekee ndiyo hufunzwa kwa urejeshaji wa mstari, bila BPTT. Katika mkutano wa ICML 2001 John Lafferty, Andrew McCallum na Fernando Pereira walianzisha **Conditional Random Fields (CRF)** (Na. 164), ambazo husawazisha kimataifa uwezekano wa mfuatano mzima wa pato ![](images/image220.png) na kuondoa upendeleo wa lebo wa modeli za Markov zilizosawazishwa ndani. Katika mwaka huohuo toleo la kwanza la monografia ya msingi ya kitakwimu ya Hastie, Tibshirani na Friedman, *"The Elements of Statistical Learning"* (Na. 165), lilitoka.

## **2002**

**Vikoa:** Diffusion Foundations Loops  
Mwaka 2002 Geoffrey Hinton alichapisha katika *Neural Computation* algoriti ya **mchepuko linganishi (![](images/image2.png)\-hatua Contrastive Divergence, CD\-![](images/image2.png))** (Na. 166\)142, iliyoharakisha kwa kiasi kikubwa mafunzo ya modeli za nishati na RBMs: badala ya mlingano mrefu wa mnyororo wa Markov kuelekea msongamano wa usawa ulioundwa, awamu hasi ya mwinuko hukadiriwa kwa hatua ![](images/image221.png) tu za sampuli ya Gibbs, kuanzia na vekta halisi ya data. Wolfgang Maass, Thomas Natschläger na Henry Markram waliwasilisha mfano wa mpigo (*spiking*) wa mitandao ya hifadhi — **liquid state machines (LSM)** (Na. 167); Michael Collins katika EMNLP alipanua *perceptron* na nadharia ya Novikoff hadi kazi za ubashiri wa mifululizo yenye muundo kwa usimbuzi wa Viterbi (Na. 168); na Ronan Collobert, Samy Bengio na Johnny Mariéthoz walitoa maktaba huria ya kimoduli ya C++ **Torch** (Na. 169), iliyokuwa mzazi wa PyTorch ya kisasa.

## **2003**

**Vikoa:** Foundations Attention/LLM Encoder  
Mwaka 2003 Yoshua Bengio, Réjean Ducharme, Pascal Vincent na Christian Jauvin walichapisha katika *JMLR* makala *"A Neural Probabilistic Language Model"* (Na. 170), iliyobadilisha hesabu kipande-kipande za ![](images/image53.png)\-grams kwa matriki inayofunzwa ya **vipachiko vizito vya maneno** ![](images/image222.png) na *perceptron* laini juu ya dirisha lililounganishwa la tokeni zilizotangulia ![](images/image223.png):  
![](images/image224.png)  
Mafunzo ya pamoja ya vipachiko na safu iliyofichika yalihamisha uzito wa uwezekano kwenda mchanganyiko wa maneno ulio karibu kisemantiki ambao haukuwahi kutokea halisi katika korpasi, na kufungua njia ya moja kwa moja kuelekea LLMs za kisasa. Katika mwaka huohuo Patrice Simard, Dave Steinkraus na John Platt walianzisha upotoshaji nyumbufu wa data na kusanifisha mbinu sahili za mkunjo katika ICDAR (kosa la 0.4% kwenye MNIST, Na. 171), na David MacKay alitoa kazi ya msingi *"Information Theory, Inference, and Learning Algorithms"* (Na. 172).

## **2004**

**Vikoa:** Optimization Foundations  
Mwaka 2004 Kyoung-Su Oh na Keechul Jung walichapisha katika *Pattern Recognition* makala *"GPU Implementation of Neural Networks"* (Na. 173), ambayo kwa mara ya kwanza ilihamisha uzidishaji wa matriki wa mtandao wa neva uliounganishwa kikamilifu kwenye bomba la *pixel-shader* la kadi ya michoro (ATI Radeon 9700 Pro) kwa **ongezeko la kasi la mara 20** ikilinganishwa na kichakataji kikuu7. Katika mkutano wa ICML 2004 Andrew Ng alithibitisha kwa ukali kuwa, kukiwa na idadi ya kipeo ya sifa za kelele, ugumu wa sampuli wa udhibiti wa ![](images/image137.png) hukua kilogarithmu tu ![](images/image225.png), ilhali kwa mbinu zisizobadilika kwa mzunguko zenye adhabu ya ![](images/image226.png) hukua kimstari ![](images/image227.png) (Na. 174). Katika NIPS Max Welling, Michal Rosen-Zvi na Geoffrey Hinton walipanua muundo wa RBM hadi usambazaji endelevu wa familia ya kipeo (**Exponential Family Harmoniums**, Na. 175\)162.

## **2005**

**Vikoa:** Diffusion STT Encoder Foundations  
Mwaka 2005 Aapo Hyvärinen alichapisha katika *JMLR* mbinu ya **uoanishaji wa alama (Score Matching)** (Na. 176\)161, iliyowezesha kufunza misongamano ya nishati isiyosawazishwa ![](images/image228.png) bila kukokotoa chaguo-msingi la mgawanyo ![](images/image229.png) kwa kupunguza tofauti ya miinuko ya logi-msongamano kuhusiana na vekta ya data ![](images/image230.png) (ikiondoa ![](images/image231.png) isiyojulikana kwa ujumuishaji kwa sehemu):  
![](images/image232.png)  
Katika mwaka huohuo Alex Graves na Jürgen Schmidhuber waliunganisha LSTM yenye malango na ukunjaji wa pande mbili katika muda (**BiLSTM**) na uenezaji nyuma kamili kupitia malango kwa uainishaji wa fonimu za usemi (Na. 177); Sumit Chopra, Raia Hadsell na Yann LeCun walianzisha katika CVPR chaguo-msingi la hasara ya kipimo **Contrastive Loss** (Na. 178); Marco Gori, Gabriele Monfardini na Franco Scarselli walipendekeza uundaji wa kwanza wa **mitandao ya neva ya grafu (GNN)** (Na. 179); na Frederic Morin na Yoshua Bengio waliharakisha safu ya pato ya modeli za lugha kutoka ![](images/image233.png) hadi ![](images/image234.png) kwa njia ya **Softmax ya kihierarkia** juu ya mti wa jozi wa maneno (Na. 180).

## **2006**

**Vikoa:** STT Foundations Encoder  
Katika mkutano wa ICML 2006 Alex Graves, Santiago Fernández, Faustino Gomez na Jürgen Schmidhuber waliwasilisha utaratibu wa **Connectionist Temporal Classification (CTC)** (Na. 181), ambao ulikomboa utambuzi wa usemi na mwandiko wa mkono kutoka hitaji la kuweka lebo za fonimu fremu-kwa-fremu. Kwa kupanua alfabeti kwa alama tupu ![](images/image235.png) (*blank*) na kuanzisha kiendeshaji kinachokunja marudio na nafasi tupu ![](images/image236.png), CTC inakokotoa uwezekano halisi wa unukuzi lengwa ![](images/image237.png) kwa kujumlisha njia zote zinazokubalika za upatanisho za urefu ![](images/image6.png) kwa mbinu ya upangaji programu unaobadilika wa mbele–nyuma katika ![](images/image238.png):  
![](images/image239.png)  
Wakati huohuo Geoffrey Hinton, Simon Osindero na Yee-Whye Teh walichapisha mafunzo ya awali ya safu-kwa-safu ya **Deep Belief Nets** kutoka rundo la RBMs (Na. 182\)142, na Hinton na Ruslan Salakhutdinov walionyesha katika jarida la *Science* ubanaji usio wa mstari wa data kwa visimbaji-visimbuzi vya kina na urekebishaji maalum kwa uenezaji nyuma (Na. 183), wakirudisha mitandao ya kina katikati ya umakini wa kisayansi. Mwaka ulikamilishwa na utafiti wa msingi wa modeli za nishati wa Yann LeCun na waandishi wenza (Na. 184\) na kitabu maarufu cha kiada cha Christopher Bishop, *"Pattern Recognition and Machine Learning"* (Na. 185\)164.

## **2007**

**Vikoa:** Foundations Optimization Encoder  
Mwaka 2007 Yoshua Bengio, Pascal Lamblin, Dan Popovici na Hugo Larochelle walionyesha katika NIPS (*"Greedy Layer-Wise Training of Deep Networks"*, Na. 186\)163 kuwa mafunzo ya awali ya pupa ya safu-kwa-safu ya visimbaji-visimbuzi vya hakika huanzisha mitandao ya kina kwa mafanikio sawa na RBMs za nasibu. Katika mkutano huohuo Léon Bottou na Olivier Bousquet walichapisha kazi *"The Tradeoffs of Large Scale Learning"* (Na. 187), wakithibitisha kuwa, kwa bajeti maalum ya muda wa ukokotoaji katika hali ya sampuli kubwa, kushuka rahisi kwa mwinuko wa nasibu wa daraja la kwanza (SGD) hupunguza hatari inayotarajiwa ya ujumlishaji kwa ufanisi zaidi kiusawazishaji kuliko viboreshaji vizito vya daraja la pili. Andriy Mnih na Geoffrey Hinton walianzisha **Log-Bilinear Language Model** (Na. 188), na Ruslan Salakhutdinov, Andriy Mnih na Geoffrey Hinton walitumia RBMs katika uchujaji wa mapendekezo wa mtindo wa ufafanuzi wa matriki kwenye Netflix Prize (Na. 189).

## **2008**

**Vikoa:** Encoder Diffusion Attention/LLM  
Katika mkutano wa ICML 2008 Pascal Vincent, Hugo Larochelle, Yoshua Bengio na Pierre-Antoine Manzagol waliwasilisha **visimbaji-visimbuzi vya kuondoa kelele (Denoising Autoencoders, DAE)** (Na. 190\)161: vekta ya pembejeo huchafuliwa kwa makusudi kwa kuweka sufuri vipengele kwa nasibu (ufunikaji) au kwa kelele ya Gaussian ![](images/image240.png), na mtandao unafunzwa kuelekeza nukta yenye kelele kurudi kwenye uso wa data safi ![](images/image241.png)165. Ubadilishaji huu sahili wa ujenzi upya wa utambulisho kwa uondoaji kelele ukawa daraja la moja kwa moja la kidhana kwenda uundaji wa modeli za lugha zilizofunikwa (BERT, LLaDA) pamoja na uoanishaji wa alama wa mtawanyiko. Katika ICML hiyohiyo Ronan Collobert na Jason Weston walifunza muundo mmoja wa mkunjo wenye vipachiko vya maneno vilivyofunzwa awali kwenye Wikipedia kutatua kazi sita za NLP kwa pamoja bila uhandisi wa mikono wa sifa (Na. 191), na Laurens van der Maaten na Geoffrey Hinton walianzisha katika *JMLR* algoriti ya kuonyesha nyuso za data **t-SNE** (Na. 192).

## **2009**

**Vikoa:** Encoder Optimization Foundations  
Mwaka 2009 matukio matatu yalikutana yaliyoandaa upanuzi wa ujifunzaji wa kina wa kisasa. Jia Deng, Fei-Fei Li na waandishi wenza waliwasilisha katika CVPR korpasi ya kihierarkia **ImageNet** (zaidi ya picha milioni 14 zenye lebo, Na. 193\)167; Rajat Raina, Anand Madhavan na Andrew Ng katika ICML walifunza mitandao ya kina ya vigezo milioni 100 kwenye viini vinavyoweza kupangwa vya **CUDA GPU** kwa **ongezeko la kasi la mara 70** juu ya CPUs za viini vingi (Na. 194); na Yoshua Bengio, Jérôme Louradour, Ronan Collobert na Jason Weston walirasimisha **ujifunzaji wa mtaala (Curriculum Learning)** (Na. 195\) — ongezeko la hatua kwa hatua la ugumu na urefu wa mifano ya mafunzo, ambalo likawa hatua ya lazima ya mafunzo endelevu kwa muktadha mrefu na ubora wa juu katika LLMs zote za kisasa na vizalishaji vya video59. Katika mwaka huohuo Salakhutdinov na Hinton walibuni **mashine za kina za Boltzmann (DBM)** zenye miunganisho ya pande mbili baina ya safu (Na. 196), na Franco Scarselli et al. walithibitisha mlingano wa kihisabati wa mitandao ya grafu **GNN** katika *IEEE TNN* (Na. 197).

## **2010**

**Vikoa:** Foundations Optimization Loops  
Mwaka 2010 vikwazo vikuu vya kufunza mitandao ya kina ya mbele kuanzia mwanzo bila mafunzo ya awali ya safu-kwa-safu viliondolewa. Xavier Glorot na Yoshua Bengio katika mkutano wa AISTATS (Na. 198\) walionyesha kuwa, ili kuhifadhi wakati huohuo mtawanyiko wa ishara katika mkondo wa mbele na mtawanyiko wa miinuko katika mkondo wa nyuma, uzito wa safu lazima uanzishwe kwa mtawanyiko wa **Glorot (Xavier Initialization)**:  
![](images/image242.png)  
Katika mkutano wa ICML 2010 Vinod Nair na Geoffrey Hinton walichapisha kazi *"Rectified Linear Units Improve Restricted Boltzmann Machines"* (Na. 199), wakileta katika matumizi mapana kichochezi cha mstari wa vipande **ReLU** ![](images/image243.png) chenye kinyumbuo cha kitengo kwenye nusu-mhimili chanya. Katika mwaka huohuo Tomáš Mikolov na waandishi wenza waliwasilisha katika Interspeech **modeli ya lugha ya mtandao wa neva wa kujirudia (RNNLM)** kwa utambuzi wa usemi (Na. 200), Michael Gutmann na Aapo Hyvärinen walinyumbulisha **ukadiriaji wa ulinganisho wa kelele (NCE)** (Na. 201), James Martens alifunza mitandao ya kina bila mafunzo ya awali kwa mbinu ya daraja la pili **Hessian-Free** (Na. 202), na kikusanyaji cha unyumbulishaji wa kiotomatiki wa tensa za kiishara kwenye GPU **Theano** cha James Bergstra na kundi la Bengio kilitoka (Na. 203).

## **2011**

**Vikoa:** Optimization Diffusion Foundations STT  
Mwaka 2011 John Duchi, Elad Hazan na Yoram Singer walichapisha katika *JMLR* kiboreshaji kinachobadilika **AdaGrad** (Na. 204\)168, kinachosawazisha hatua ya kila kuratibu kwa kipeuo cha pili cha jumla iliyokusanywa ya miraba ya miinuko yake iliyopita ![](images/image244.png), jambo lililoanzisha familia nzima ya mbinu zinazobadilika za uboreshaji kwa mitandao ya kina.  
Katika majira ya joto ya 2011 Pascal Vincent alichapisha katika *Neural Computation* makala ya msingi ya kinadharia *"A Connection Between Score Matching and Denoising Autoencoders"* (**Denoising Score Matching, DSM**, Na. 205\)161. Vincent alithibitisha kwa ukali kuwa kufunza kisimbaji-kisimbuzi kukandamiza kelele ya Gaussian ![](images/image245.png) ni sawa na kukadiria chaguo-msingi la alama la msongamano uliolainishwa wa Parzen ![](images/image246.png) *bila kukokotoa vinyumbuo vya pili vya Jacobian*166:  
![](images/image247.png)  
Kwa kuzingatia kuwa ![](images/image248.png), fomula hii ndiyo kiini cha moja kwa moja cha kihisabati cha modeli zote endelevu za mtawanyiko (NCSN, DDPM, Score SDE)142. Katika mwaka huohuo Glorot, Bordes na Bengio walihalalisha uchache wa mitandao ya kina ya ReLU (Na. 206), Max Welling na Yee-Whye Teh waliunganisha mwinuko wa nasibu na mienendo ya Langevin katika **SGLD** (Na. 207), Frank Seide, Gang Li na Dong Yu walipata mafanikio makubwa katika utambuzi wa kiviwanda wa usemi wa mazungumzo kwa mseto wa **CD-DNN-HMM** (Na. 208), na Collobert et al. walichapisha makala ya muhtasari *"Natural Language Processing (Almost) from Scratch"* katika *JMLR* (Na. 209).

## **2012**

**Vikoa:** Encoder STT Optimization Loops  
Mnamo Desemba 2012 Alex Krizhevsky, Ilya Sutskever na Geoffrey Hinton waliwasilisha katika NIPS mtandao wa mkunjo wa safu nane **AlexNet** (Na. 210\)96, uliopunguza kosa la Top-5 kwenye ImageNet ILSVRC-2012 kutoka 26.2% hadi **15.3%** (usahihi wa Top-1 63.3%). Mafanikio ya AlexNet yaliunganisha vigezo milioni 60, kutokuwa na mstari kwa **ReLU** (ambako kuliharakisha mlingano mara 6 ikilinganishwa na ![](images/image249.png)), utupaji wa nasibu wa neuroni, **Dropout**, kukandamiza ushirikiano kupita kiasi wa sifa (Hinton et al., 2012, Na. 212\) na mafunzo sambamba ya modeli kwenye kadi mbili za michoro za NVIDIA GTX 580 167.  
Wakati huohuo, mnamo Novemba 2012, Alex Graves alichapisha muundo wa **RNN-Transducer (RNN-T)** (Na. 211), ulioondoa dhana ya uhuru wenye masharti ya matokeo ya CTC kwa kuunganisha kisimbaji cha sauti ![](images/image250.png) na mtandao wa ubashiri wa maandishi unaojirejelea ![](images/image251.png) katika mtandao wa pamoja **Joiner** ![](images/image252.png) wenye ujumuishaji wa pembeni juu ya kimiani cha vipimo viwili ![](images/image253.png) — kiwango cha mifumo yote ya utambuzi wa usemi wa mtiririko hadi TDT ya kisasa170. Katika mwaka huohuo ziliibuka skela ya hatua ya mzizi wa wastani wa mraba unaosogea **RMSProp** ya Hinton na mbinu isiyo na vipimo **Adadelta** ya Matthew Zeiler (Na. 213), mfumo uliosambazwa wa nguzo **DistBelief** wa Jeff Dean et al. (Na. 214), mikusanyiko ya GPU-CNN ya Dan Cireşan, Ueli Meier na Jürgen Schmidhuber yenye usahihi wa kwanza unaozidi binadamu katika utambuzi wa alama za barabarani (Na. 215\)155 na uthibitisho wa ufanisi wa utafutaji wa nasibu wa vigezo-kuu wa Bergstra na Bengio (Na. 216).

## **2013**

**Vikoa:** Encoder Diffusion Foundations Optimization  
Mnamo Desemba 2013 Diederik Kingma na Max Welling walichapisha **Kisimbaji-Kisimbuzi cha Mabadiliko (Variational Autoencoder, VAE)** (*"Auto-Encoding Variational Bayes"*, Na. 217; kwa kujitegemea Danilo Rezende, Shakir Mohamed na Daan Wierstra, Na. 218), ambacho hukuza mpaka wa chini wa mabadiliko juu ya uwezekano (**ELBO**):  
![](images/image254.png)  
**Hila ya urekebishaji upya (*reparameterization trick*)** ![](images/image255.png) iliyoanzishwa na waandishi ilihamisha unasibu kwenda kelele ya nje na kuwezesha kufunza visimbaji vyovyote vya kina vya uwezekano kwa uenezaji nyuma wa kawaida; ni nafasi hizi zilizobanwa za VAE haswa ambazo leo huunda msingi uliofichika wa vizalishaji vyote kinara vya picha, video na usemi mrefu74.  
Sambamba na hilo Tomáš Mikolov na waandishi wenza katika Google waliwasilisha miundo ya ulinganisho **Word2Vec** (Skip-Gram na CBOW yenye sampuli hasi, Na. 219), iliyopanua mafunzo ya uwakilishi wa vekta za maneno hadi korpasi za mabilioni ya maneno zenye muundo wa kisemantiki wa mstari. Min Lin, Qiang Chen na Shuicheng Yan walianzisha mikunjo ya nukta-kwa-nukta ya 1×1 na ujumuishaji wa wastani wa kimataifa katika **Network in Network** (Na. 220), Ian Goodfellow et al. walipendekeza kichochezi **Maxout** (Na. 221), Volodymyr Mnih na timu ya DeepMind waliunganisha mtandao wa mkunjo na Q-learning na bafa ya uzoefu katika **DQN** kwenye michezo ya Atari (Na. 222), Andrew Saxe, James McClelland na Surya Ganguli walithibitisha kuhifadhiwa kwa thamani za kipekee za Jacobian chini ya **uanzishaji wa ulalo** wa mitandao ya kina (Na. 223\)175, na Rie Johnson na Tong Zhang walianzisha upunguzaji wa mtawanyiko wa mwinuko **SVRG** (Na. 224).

## **2014**

**Vikoa:** Attention/LLM Loops Diffusion Encoder Optimization  
Mwaka 2014 umakini laini unaonyumbulika kwa kinyumbuo, mitandao zalishi ya kiushindani na kiboreshaji kikuu cha ujifunzaji wa kina wa kisasa vilizaliwa. Kufuatia modeli ya **Seq2Seq** ya Ilya Sutskever, Oriol Vinyals na Quoc Le (Na. 225), iliyobana sentensi ya pembejeo kuwa vekta moja tuli ya LSTM, Dzmitry Bahdanau, Kyunghyun Cho na Yoshua Bengio (*"Neural Machine Translation by Jointly Learning to Align and Translate"*, Na. 226\) waliondoa kizuizi cha taarifa cha vekta tuli, wakiruhusu kisimbuzi katika kila hatua ![](images/image256.png) kutoa uzito kwa kubadilika kwa hali zote zilizofichika za kisimbaji ![](images/image257.png) (**umakini wa nyongeza**):  
![](images/image258.png)  
Katika mwaka huohuo Kyunghyun Cho et al. walirahisisha seli ya kujirudia yenye malango kuwa malango mawili katika **GRU** (![](images/image259.png), Na. 227), na Alex Graves, Greg Wayne na Ivo Danihelka waliupa mtandao wa neva kumbukumbu ya nje ya matriki inayonyumbulika kwa kinyumbuo katika **Neural Turing Machine (NTM)** (Na. 228). Katika NIPS 2014 Ian Goodfellow na waandishi wenza waliunda mchezo wa minimax wa kizalishaji na mbaguzi, **GAN** (![](images/image260.png), Na. 229), na mnamo Desemba Diederik Kingma na Jimmy Ba walichapisha kiboreshaji **Adam** (Na. 230), kilichounganisha makadirio yanayosogea kipeo ya momenti ya kwanza na ya pili ya mwinuko pamoja na marekebisho ya upendeleo wa sufuri. Katika maono ya kompyuta na vipachiko ziliibuka misururu ya viini vyembamba vya 3×3, **VGG**, ya Simonyan na Zisserman (Na. 231\)176, vizuizi vya vipimo vingi **GoogLeNet / Inception** vya Szegedy et al. (Na. 232), ufafanuzi wa matriki ya kutokea pamoja kwa maneno **GloVe** wa Pennington et al. (Na. 233), kazi ya Goodfellow et al. kuhusu asili ya mstari ya **usumbufu wa kiushindani (FGSM)** (Na. 234\) na maktaba ya **Caffe** ya Yangqing Jia (Na. 235).

## **2015**

**Vikoa:** Foundations Diffusion Encoder Optimization STT  
Mwaka 2015 kizuizi cha kuzorota kwa kina cha mtandao kilishindwa na, wakati huohuo, mtawanyiko wa kimwendo-joto ulirasimishwa. Wakiendeleza barabara kuu zenye malango za **Highway Networks** za Rupesh Srivastava, Klaus Greff na Jürgen Schmidhuber (![](images/image261.png), Na. 236\)7, Kaiming He, Xiangyu Zhang, Shaoqing Ren na Jian Sun walirahisisha upitishaji wa ishara hadi nyongeza halisi ya utambulisho katika **ResNet-152** (Na. 237; pamoja na uanzishaji wa **Kaiming Init** ![](images/image262.png) kwa ReLU, Na. 238\)61:  
![](images/image263.png)  
Kitengo cha nyongeza ![](images/image264.png) katika Jacobian kilihakikisha mtiririko wa mwinuko usiotoweka kupitia mamia ya safu na kuleta ushindi katika ILSVRC-2015 kwa kosa la mkusanyiko la 3.57%34.  
Katika mwaka huohuo Sergey Ioffe na Christian Szegedy walianzisha **Batch Normalization** (Na. 239\)178; Olaf Ronneberger, Philipp Fischer na Thomas Brox walibuni muundo linganifu wa kisimbaji–kisimbuzi cha mkunjo chenye upitishaji wa kuruka wa ramani za sifa za nafasi, **U-Net** (Na. 240\)179; na Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan na Surya Ganguli walichapisha katika ICML 2015 makala tangulizi *"Deep Unsupervised Learning using Nonequilibrium Thermodynamics"* (Na. 241), wakianzisha mnyororo wa mbele wa Markov wa uongezaji kelele wa mtawanyiko ![](images/image265.png) na mnyororo wa nyuma unaofunzwa wa urejeshaji zalishi ![](images/image266.png). Mwaka ulikamilishwa na **unyonyaji maarifa** unaotegemea joto wa Hinton, Vinyals na Dean (Na. 242), makadirio ya Fisher **K-FAC** ya Martens na Grosse (Na. 243), umakini wa skela wa Luong (Na. 244), miundo ya usemi ya mwisho-hadi-mwisho **LAS** ya Chan et al. (Na. 245\) na **DeepSpeech 2** ya Amodei et al. (Na. 246), ugawaji wa maneno-ndogo **BPE** wa Sennrich et al. (Na. 247\) na kutolewa wazi kwa mfumo wa **TensorFlow** (Na. 248).

## **2016**

**Vikoa:** TTS Loops Foundations Optimization Encoder  
Mwaka 2016 mifumo ya urekebishaji wa kanuni kwa kila tokeni, mizunguko inayobadilika ya kujirudia na usanisi wa sauti unaojirejelea ilichukua umbo. Jimmy Ba, Jamie Kiros na Geoffrey Hinton walipendekeza **Layer Normalization (LayerNorm)** (Na. 249), ambayo husawazisha vekta ya sifa ya kila tokeni binafsi bila kutegemea ukubwa wa kundi, na Kaiming He et al. walithibitisha kuwa kuhamisha urekebishaji wa kanuni ndani ya tawi la baki (**Pre-LN ResNet**: ![](images/image267.png), Na. 250\) huhifadhi shina safi la utambulisho katika kina cha zaidi ya safu 1000 61. Alex Graves alianzisha utaratibu wa **Muda wa Ukokotoaji Unaobadilika (ACT)** (Na. 251\)41, unaoruhusu mtandao kufanya idadi inayobadilika inayojifunzwa ya mizunguko ya ndani juu ya kila tokeni chini ya udhibiti wa lango la kusimamisha la sigmoidi (*ponder cost*) — msingi wa moja kwa moja wa kina kinachobadilika katika Universal Transformer, Ouro na Huginn41. Dan Hendrycks na Kevin Gimpel walipendekeza kutokuwa na mstari laini cha kiuwezekano **GELU** ![](images/image268.png) (Na. 252).  
Katika usanisi wa usemi Aäron van den Oord na timu ya DeepMind waliwasilisha **WaveNet** (Na. 253\) — rundo la mikunjo ya 1D ya kisababishi iliyopanuliwa yenye ukuaji wa kipeo wa upanuzi ![](images/image269.png) na kutokuwa na mstari kwenye malango ![](images/image270.png), ambayo kwa mara ya kwanza ilileta usanisi wa mawimbi ya sauti karibu na sauti asilia. Katika mwaka huohuo Laurent Dinh, Jascha Sohl-Dickstein na Samy Bengio walibuni mitiririko ya kusawazisha inayogeuzika **RealNVP** (Na. 254); Eric Jang et al. walinyumbulisha ulegezaji wa kategoria unaonyumbulika kwa kinyumbuo **Gumbel-Softmax** (Na. 255\)54; Thomas Kipf na Max Welling walirasimisha **mitandao ya mkunjo wa grafu (GCN)** ya spektra (Na. 256); Gao Huang et al. waliwasilisha **DenseNet** (Na. 257\)180; Ilya Loshchilov na Frank Hutter walianzisha ratiba ya kosaini ya kiwango cha kujifunza **SGDR / Cosine Annealing** (Na. 258); na kitabu maarufu cha kiada cha Goodfellow, Bengio na Courville, *"Deep Learning"* (MIT Press, Na. 259\)8, kilitoka.

## **2017**

**Vikoa:** Attention/LLM MoE TTS Encoder Optimization  
Mnamo Juni 2017 Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser na Illia Polosukhin walichapisha makala *"Attention Is All You Need"* (Na. 260\)182, wakibadilisha minyororo ya kujirudia na mikunjo kwa muundo wa **Transformer** unaotegemea umakini-binafsi wa vichwa vingi wa bidhaa ya nukta yenye skela (**Multi-Head Attention, MHA**):  
![](images/image271.png)  
Kipengele ![](images/image272.png) huimarisha mtawanyiko wa *logits* kabla ya softmax, urefu wa njia ya ishara kati ya nafasi zozote mbili za mfuatano hupunguzwa hadi ![](images/image59.png), na usambamba kamili juu ya tokeni zote ![](images/image6.png) wakati wa mafunzo huoana kikamilifu na uzidishaji wa tensa wa GPU, kwa gharama ya ugumu wa kimraba ![](images/image273.png).  
Katika mwaka huohuo wa 2017 kazi nyingine tano zilitoka zilizounda sura ya mifumo ya kisasa ya aina nyingi na michache. Noam Shazeer na waandishi wenza waliwasilisha katika ICLR **Sparsely-Gated Mixture-of-Experts** (Na. 261\)184, wakipanua modeli ya lugha hadi vigezo bilioni 137 kupitia uelekezaji mchache ![](images/image274.png) wenye adhabu saidizi ya kusawazisha mzigo wa wataalamu. Aäron van den Oord, Oriol Vinyals na Koray Kavukcuoglu walibuni **VQ-VAE** (Na. 262), wakianzisha ukadiriaji wa vekta wa nafasi iliyofichika katika kitabu cha misimbo kipande-kipande chenye ukadiriaji wa mwinuko wa mwisho-hadi-mwisho kupitia Straight-Through Estimator — utaratibu wa msingi wa kodeki zote za kisasa za neva za sauti. Yuxuan Wang et al. (**Tacotron**, Na. 263\) na Jonathan Shen et al. (**Tacotron 2**, Na. 264\) walijenga usanisi wa usemi wa mwisho-hadi-mwisho "maandishi ![](images/image275.png) spektrogramu ya mel ![](images/image275.png) *neural vocoder*". Katika uboreshaji Ilya Loshchilov na Frank Hutter walitenganisha kupungua kwa uzito kutoka momenti ya pili inayobadilika katika **AdamW** (![](images/image276.png), Na. 265), John Schulman et al. walibuni mwinuko wa sera wa mbadala uliokatwa **PPO** (Na. 266\)158, na Martin Arjovsky, Soumith Chintala na Léon Bottou waliimarisha mitandao ya kiushindani kwa kipimo cha Wasserstein, **WGAN** (Na. 267). Ghala la usanifu lilikamilishwa na mikunjo inayotenganishwa kwa kina **MobileNets** ya Howard et al. (Na. 268), umakini wa chaneli **SENet** wa Hu et al. (Na. 269), kichochezi **Swish / SiLU** ![](images/image277.png) cha Ramachandran et al. (Na. 270\) na umakini wa grafu **GAT** wa Veličković et al. (Na. 271).

## **2018**

**Vikoa:** Encoder Attention/LLM Loops TTS Optimization  
Mwaka 2018 mafunzo ya awali ya transfoma kwenye korpasi kubwa zisizo na lebo yaligawanyika katika matawi mawili yanayokamilishana. Kufuatia uwakilishi wa kimuktadha wa BiLSTM wa **ELMo** wa Matthew Peters et al. (Na. 272), Alec Radford na waandishi wenza katika OpenAI waliwasilisha kisimbuzi cha kisababishi kinachojirejelea **GPT-1** (Na. 273), na Jacob Devlin, Ming-Wei Chang, Kenton Lee na Kristina Toutanova katika Google walibuni kisimbaji cha kina cha pande mbili **BERT** (Na. 274\)186, kilichofunzwa kurejesha 15% ya tokeni zilizofunikwa nasibu (**Masked Language Modeling, MLM**) kutoka muktadha kamili wa kushoto na kulia.  
Wakati huohuo Mostafa Dehghani na waandishi wenza walianzisha **Universal Transformer** (Na. 275\)187 — transfoma ya kwanza yenye mizunguko ya ushiriki wa uzito kando ya kina na usimamishaji wa ACT kwa kila tokeni, ikithibitisha ujumla wake wa kiukokotoaji katika kina kinachobadilika na kuweka msingi wa moja kwa moja wa modeli za kisasa za Huginn na Ouro. Ricky Chen, Yulia Rubanova, Jesse Bettencourt na David Duvenaud walipita hadi kikomo endelevu cha mtandao wa baki ![](images/image278.png) katika **Neural ODE**, yenye mafunzo kwa mbinu ya milinganyo ambatanishi katika kumbukumbu ya ![](images/image59.png) kuhusiana na kina (Na. 276\)190. Katika mwaka huohuo Aäron van den Oord, Yazhe Li na Oriol Vinyals waliunda kiutendaji cha ulinganisho **InfoNCE** ndani ya **CPC** (Na. 277\)191; Kingma na Dhariwal walibuni kizalishaji kinachogeuzika **Glow** (Na. 278), kilichorekebishwa na Ryan Prenger et al. kuwa *vocoder* ya haraka ya usemi inayotegemea mtiririko **WaveGlow** (Na. 279); Yuxin Wu na Kaiming He walianzisha **GroupNorm** (Na. 280); katika uboreshaji ziliibuka **Adafactor** ya daraja la chini ya Shazeer na Stern (Na. 281\)192 na kirekebisha-hali cha mkunjo wa matriki **Shampoo** cha Gupta, Koren na Singer (Na. 282\)160; Arthur Jacot et al. walielezea hali ya **neural tangent kernel (NTK)** (Na. 283); na Taku Kudo na John Richardson walitoa kitenganishi cha tokeni **SentencePiece** (Na. 284\)73.

## **2019**

**Vikoa:** Attention/LLM Loops TTS Diffusion Optimization  
Mwaka 2019 mfumo wa kihandisi wa kisimbuzi cha kisasa cha LLM na miundombinu ya mafunzo yake yaliyosambazwa ulichukua umbo. Alec Radford na waandishi wenza katika **GPT-2** (vigezo 1.5B, Na. 285\)1 waliimarisha mpango wa **Pre-LN** na utekelezaji wa kazi za *zero-shot* kwa uendelezaji wa lugha. Biao Zhang na Rico Sennrich waliwasilisha **RMSNorm** (Na. 286\)28, wakitupa uwekaji katikati wa wastani wa LayerNorm na kubakiza tu urekebishaji wa kanuni usiotegemea skela kwa ukubwa wa mzizi wa wastani wa mraba:  
![](images/image279.png)  
jambo lililoharakisha urekebishaji wa kanuni kwenye GPUs na kuwa kiwango cha karibu miundo yote huria ya 2023–2026 196. Mnamo Novemba Noam Shazeer alichapisha **Multi-Query Attention (MQA)** (Na. 287\)49, akibainisha kikwazo cha usimbuzi unaojirejelea kinachosababishwa na kipimo data cha kumbukumbu ya HBM wakati wa kusoma kache ya KV na kupendekeza mielekeo ya pamoja ![](images/image39.png) kwa vichwa vyote vya hoja.  
Katika modeli zenye mizunguko na muktadha mrefu Shaojie Bai, Zico Kolter na Vladlen Koltun walibuni **Deep Equilibrium Models (DEQ)** (Na. 288), zinazotafuta nukta tuli ya mzunguko ![](images/image178.png) kwa kitatuzi cha nambari cha mizizi na kuinyumbulisha kianalitiki kupitia nadharia ya chaguo-msingi iliyojificha katika kumbukumbu ya ![](images/image59.png); Zhenzhong Lan et al. walitumia ushiriki kamili wa uzito wa safu katika **ALBERT** (Na. 289\)189; Colin Raffel et al. walianzisha upendeleo linganishi wa jedwali wa umakini katika **T5** (Na. 290\)72; na Zihang Dai et al. waliunganisha kujirudia kwa vipande na nafasi linganishi katika **Transformer-XL** (Na. 291\)190. Katika usanisi wa usemi Yi Ren et al. walibuni transfoma isiyojirejelea **FastSpeech** yenye kidhibiti wazi cha muda wa fonimu (**Length Regulator**, Na. 292), ikiharakisha uzalishaji wa spektrogramu za mel kwa viwango viwili vya ukubwa bila kupoteza uthabiti. Yang Song na Stefano Ermon walifufua uundaji zalishi kwa alama kwenye kimiani cha vipimo vingi vya kelele katika **NCSN** (Na. 293). Mwaka ulikamilishwa na upanuzi wa pamoja wa CNNs, **EfficientNet**, wa Tan na Le (Na. 294\)178, kisimbaji cha sauti kinachojisimamia **wav2vec** cha Schneider et al. (Na. 295), usambamba wa tensa ndani ya safu **Megatron-LM** kutoka NVIDIA (Na. 296\)198, ugawaji wa hali za kiboreshaji na uzito **ZeRO** kutoka Microsoft DeepSpeed (Na. 297\)73 na makala rejea ya Adam Paszke et al. kuhusu **PyTorch** (Na. 298).

## **2020**

**Vikoa:** Attention/LLM Diffusion Encoder STT TTS Loops/SSM  
Mwaka 2020, modeli za lugha, uzalishaji unaotegemea mtawanyiko, maono ya kompyuta na teknolojia ya usemi vyote vilibadilika kwa wakati mmoja. Jared Kaplan na waandishi wenza walibaini **sheria za upanuzi (*scaling laws*)** za kipeo za hasara ya modeli ya lugha kama chaguo-msingi la idadi ya vigezo, data na bajeti ya FLOPs ![](images/image280.png) (Na. 299\)4, ambazo Tom Brown na timu ya OpenAI walizitekeleza katika **GPT-3** ya vigezo bilioni 175 yenye ujifunzaji unaoibuka ndani ya muktadha (Na. 300). Noam Shazeer alianzisha familia yenye malango ya vizuizi vilivyounganishwa kikamilifu **SwiGLU** ![](images/image281.png) (Na. 301\)199, iliyochukua nafasi ya MLP ya kawaida ya safu mbili katika LLMs za kisasa, huku Angelos Katharopoulos et al. wakigawanya umakini kupitia kiini chanya cha sifa ![](images/image282.png) katika **Linear Attention** (Na. 302\)25, wakionyesha uwili kati ya transfoma ya mstari na RNN yenye kumbukumbu ya matriki ![](images/image283.png) ya ugumu ![](images/image284.png).  
Katika modeli zalishi, Jonathan Ho, Ajay Jain na Pieter Abbeel walichapisha **DDPM** (Na. 303\)37, wakipunguza mafunzo ya mabadiliko ya mnyororo wa nyuma wa Markov hadi kubashiri kelele ya Gaussian iliyoongezwa ![](images/image285.png); Jiaming Song, Chenlin Meng na Stefano Ermon waliunda njia za hakika zisizo za Markov za kuchukua sampuli haraka za **DDIM** (Na. 304\)5; na Yang Song et al. waliunganisha mtawanyiko na ukadiriaji wa alama kuwa milinganyo endelevu ya vinyumbuo vya nasibu (**Score SDE**) na **Probability Flow ODE** ya hakika (Na. 305\)5. Katika maono ya kompyuta, Alexey Dosovitskiy, Lucas Beyer et al. waliwasilisha transfoma safi ya vipande **ViT** (picha ikigawanywa katika vipande vya 16×16 bila mikunjo, 88.55% Top-1 kwenye ImageNet kwa ViT-H/14, Na. 306\)73, sambamba na mafanikio ya ujifunzaji linganishi unaojisimamia **SimCLR** (Na. 311\)202, **MoCo** (Na. 312\) na **BYOL** isiyo na sampuli hasi (Na. 313).  
Katika uchakataji wa sauti, vipengele vitatu vya msingi vya safu ya kisasa ya usemi viliibuka: mseto wa mkunjo-transfoma **Conformer** wa Anmol Gulati et al. (Macaron-FFN \+ MHSA \+ DepthwiseConv, uliofikia **1.9% / 3.9% WER** kwenye LibriSpeech test-clean / test-other, Na. 307\)203, kisimbaji kinachojisimamia cha ukadiriaji wa mawimbi ghafi ya sauti **wav2vec 2.0** cha Alexei Baevski et al. (Na. 308\)191 na *vocoder* zalishi ya kiushindani ya vipindi vingi **HiFi-GAN** ya Jungil Kong et al. (Na. 309\)206. Hatimaye, Albert Gu, Tri Dao na waandishi wenza walinyumbulisha viendeshaji vya mwelekeo wa polinomiali za ulalo za historia endelevu ya ishara, **HiPPO** (Na. 310\)62 (msingi wa kinadharia wa S4 na Mamba), Patrick Lewis et al. walibuni muundo wa **RAG** (Na. 314), na Dmitry Lepikhin et al. walipanua MoE hadi vigezo 600B katika mfumo wa **GShard** (Na. 315\)27.

## **2021**

**Vikoa:** Attention/LLM MoE Encoder Loops/SSM TTS Diffusion Optimization  
Mwaka 2021, viwango vya usimbaji linganishi wa nafasi, urekebishaji wa daraja la chini, nafasi za hali zenye muundo na mtawanyiko uliofichika vilichukua umbo. Jianlin Su na waandishi wenza walianzisha **upachikaji wa nafasi wa mzunguko (RoPE)** katika **RoFormer** (Na. 316\)72, wakizidisha jozi za kuratibu za hoja na ufunguo kwa matriki za mzunguko za ulalo katika uso changamano zenye spektra ya kijiometri ya masafa ![](images/image286.png):  
![](images/image287.png)  
Ofir Press et al. walipendekeza adhabu za nafasi za mstari za umakini **ALiBi** (Na. 317); William Fedus, Barret Zoph na Noam Shazeer walirahisisha MoE hadi uelekezaji wa **Top-1** katika **Switch Transformer** ya vigezo trilioni 1.6 (Na. 318); na Edward Hu et al. walibuni mbinu ya **LoRA** (Na. 319\)210, inayogandisha matriki zilizofunzwa awali ![](images/image288.png) na kufunza tu usasishaji wa daraja la chini ![](images/image289.png) wa daraja ![](images/image290.png), bila ucheleweshaji wa ubashiri.  
Miongoni mwa visimbaji vya aina nyingi na vya maono, Alec Radford et al. walipatanisha nafasi za picha na maandishi kwenye jozi milioni 400 katika **CLIP** (Na. 320\)212, Kaiming He et al. walibuni kisimbaji-kisimbuzi cha vipande vilivyofunikwa kisicho linganifu **MAE** (75% ya vipande vimefunikwa, Na. 321), Mathilde Caron et al. waligundua unyonyaji-binafsi bila lebo wa transfoma za maono, **DINO** (Na. 322\)213, na Ze Liu et al. walianzisha madirisha yaliyosogezwa ya kihierarkia katika **Swin Transformer** (Na. 323). Katika uundaji wa mifululizo mirefu, Albert Gu, Karan Goel na Christopher Ré walichapisha **S4 (Structured State Spaces)** (Na. 324\)62: kwa kugawanya matriki ya HiPPO kuwa jumla ya matriki ya kawaida na ya daraja la chini (**NPLR**: ![](images/image291.png)), walipunguza ukokotoaji wa kiini cha mkunjo cha urefu ![](images/image10.png) hadi kiini cha Cauchy na FFT katika ![](images/image292.png), wakitafutia ufumbuzi kwa mara ya kwanza kazi ya Path-X ya urefu 16,384 kwenye Long Range Arena (alama ya wastani 86.09)216; sambamba na hilo, Imanol Schlag, Kazuki Irie na Jürgen Schmidhuber waliingiza kanuni ya delta ya kufuta na kuandika upya katika transfoma za mstari katika ICML 2021 (**Fast Weight Programmers**, Na. 325\)157, iliyokuwa chanzo cha moja kwa moja cha kinadharia cha DeltaNet.  
Katika nyanja za usemi na uzalishaji, Jaehyeon Kim, Jungil Kong na Juhee Son waliunganisha ubashiri wa mabadiliko, mitiririko ya kusawazisha na usanisi wa mawimbi ya kiushindani katika **VITS** (Na. 326\)217; Neil Zeghidour et al. walibuni kodeki ya kwanza ya neva ya sauti ya mwisho-hadi-mwisho yenye **ukadiriaji wa vekta za baki (RVQ)**, **SoundStream** (Na. 327\)47; Wei-Ning Hsu et al. waliwasilisha kisimbaji cha usemi kilichofunikwa **HuBERT** (Na. 328\)191; Prafulla Dhariwal na Alex Nichol walionyesha ubora wa mtawanyiko juu ya GANs katika ubora wa picha katika **ADM** (Na. 329\)219; Jacob Austin et al. walirasimisha mtawanyiko kipande-kipande wenye tokeni inayomeza \[MASK\] katika **D3PM** (Na. 330\)35; na mnamo Desemba Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser na Björn Ommer walihamisha mtawanyiko kwenda nafasi iliyobanwa ya kisimbaji-kisimbuzi cha utambuzi chenye umakini mtambuka wa maandishi katika **Latent Diffusion Models (LDM / Stable Diffusion)** (Na. 331\)179.

## **2022**

**Vikoa:** Attention/LLM Optimization Diffusion STT TTS  
Mwaka 2022, algoriti za kumbukumbu zinazozingatia maunzi, sheria za upanuzi zenye ufanisi wa ukokotoaji na mitiririko ya ODE ya mstari ulionyooka zilibadilisha uchumi wa modeli kubwa. Tri Dao, Daniel Fu, Stefano Ermon, Atri Rudra na Christopher Ré walichapisha **FlashAttention** (Na. 332\)199: kwa kugawanya matriki ![](images/image293.png) katika vizuizi ndani ya kumbukumbu ya haraka ya chipu ya GPU **SRAM** na kutumia urekebishaji halisi wa skela kwa kila kizuizi kupitia **online softmax** (yenye chimbuko kwa Milakov na Gimelshein, Na. 333):  
![](images/image294.png)  
waandishi walikokotoa umakini ulio sahihi kihisabati bila kuandika matriki ![](images/image295.png) kwenye kumbukumbu kuu ya HBM, wakipunguza matumizi ya kumbukumbu hadi ![](images/image296.png)223. Jordan Hoffmann et al. katika **Chinchilla** (Na. 334\)224 walionyesha kuwa, katika bajeti maalum ya FLOPs, hali bora ya mafunzo inahitaji upanuzi wenye uwiano wa idadi ya vigezo na tokeni za mafunzo (![](images/image297.png)), huku Greg Yang, Edward Hu et al. wakinyumbulisha uparameta wa ![](images/image298.png)**P** kwa uhamisho wa *zero-shot* wa vigezo-kuu kutoka modeli ndogo kwenda mafunzo makubwa sana (Na. 335).  
Katika uundaji zalishi, Jonathan Ho na Tim Salimans walianzisha **mwongozo bila kiainishaji (classifier-free guidance, CFG)** (Na. 336), Tero Karras et al. walipanga kimfumo urekebishaji awali wa kelele na vichukua-sampuli vya daraja la pili katika **EDM** (Na. 337\)37, na katika vuli ya 2022 Xingchao Liu, Chengyue Gong na Qiang Liu (**Rectified Flow**, Na. 338), Yaron Lipman, Ricky Chen et al. (**Flow Matching**, Na. 339\) na Michael Albergo pamoja na Eric Vanden-Eijnden (**Stochastic Interpolants**, Na. 340\) walihamisha uzalishaji kwenda kufunza nyanja za vekta za kasi za ODE za mstari ulionyooka ![](images/image71.png) kando ya muunganiko wa mstari ![](images/image299.png), pamoja na utaratibu wa kunyosha njia **Reflow**5. Mnamo Desemba, William Peebles na Saining Xie walibadilisha U-Net katika mtawanyiko uliofichika kwa transfoma inayoweza kupanuliwa yenye urekebishaji wa kanuni unaobadilika **adaLN-Zero**, **Diffusion Transformer (DiT)** (FID 2.27 kwenye ImageNet 256×256, Na. 341\)219. Katika sauti na mafunzo ya baada, ziliibuka transfoma ya ASR ya lugha nyingi **Whisper** ya Alec Radford et al., iliyofunzwa kwenye saa 680,000 za data zenye lebo dhaifu (Na. 342\)229, kodeki huria ya 24 kHz RVQ **EnCodec** ya Alexandre Défossez et al. (Na. 343\)231, upatanisho wa hatua tatu na mapendeleo ya binadamu **InstructGPT (RLHF)** wa Long Ouyang et al. (Na. 344), maelekezo ya kufikiri ya **Chain-of-Thought** ya Jason Wei et al. (Na. 345\) na viboreshaji vya biti-8 vilivyokadiriwa kwa vizuizi vya Tim Dettmers et al. (Na. 346\)169.

## **2023**

**Vikoa:** Attention/LLM MoE Loops/SSM Encoder Video STT TTS STS Optimization  
Mwaka 2023, mfumo ikolojia huria wa LLM ulipata kiwango cha usimbuzi wenye ufanisi, na modeli za kujirudia za mstari kwa mara ya kwanza zilishindana na transfoma kwenye kazi za lugha. Joshua Ainslie et al. walianzisha **Grouped-Query Attention (GQA)** (Na. 347\)39, wakishiriki vikundi ![](images/image14.png) vya funguo na thamani miongoni mwa vichwa ![](images/image13.png) vya hoja (iliyotumiwa katika **Llama 2 70B** ya Touvron et al., Na. 348 194); Woosuk Kwon et al. waliondoa ugawanyikaji wa kumbukumbu ya GPU ya kache ya KV kwa utaratibu wa kurasa **PagedAttention** katika injini ya **vLLM** (Na. 349\)232; Tri Dao aliboresha usambamba wa kiwango cha *warp* katika **FlashAttention-2** (Na. 350\)198; Hao Liu, Matei Zaharia na Pieter Abbeel walibuni **Ring Attention**, umakini uliosambazwa juu ya pete ya viongeza-kasi kwa miktadha ya tokeni milioni (Na. 351\)132; timu ya Mistral AI ilitoa mchanganyiko huria mchache wa wataalamu **Mixtral 8x7B** (Top-2 kati ya 8, Na. 352\)234; na Rafael Rafailov et al. walinyumbulisha umbo lililofungwa la upatanisho wa sera bila modeli ya zawadi, **Direct Preference Optimization (DPO)** (Na. 353\)158:  
![](images/image300.png)  
Wakati huohuo, mashambulizi ya miundo ya chini ya kimraba yenye kumbukumbu thabiti ya ubashiri ![](images/image59.png) yalijitokeza: **RWKV-4** ya Bo Peng et al. (Na. 354\)236, mtandao wa uhifadhi wa vipimo vingi **RetNet** wa Yutao Sun et al. (Na. 355\)49 na, mnamo Desemba, **Mamba (S6)** ya Albert Gu na Tri Dao (Na. 356\)25. Kwa kufanya vigezo vya nafasi ya hali ![](images/image58.png) kuwa chaguo-msingi za tokeni ya sasa ya pembejeo (**Selective SSM**) na kutekeleza uchanganuzi sambamba wa ushirikiano unaozingatia maunzi katika SRAM, Mamba ilitatua tatizo la uchujaji wa muktadha unaotegemea maudhui katika ugumu wa mstari ![](images/image296.png).  
Katika nyanja za maono, mtawanyiko wa maandishi na usemi ziliibuka kibashiri cha picha kilichofichika kisichozalisha **I-JEPA** cha Assran, LeCun et al. (Na. 357), kisimbaji linganishi cha sigmoidi ya jozi bila softmax **SigLIP** cha Zhai et al. (Na. 358\)212, modeli ya msingi ya maono **DINOv2** ya Oquab et al. (Na. 359\)176, kizalishaji cha video **Stable Video Diffusion** cha Blattmann et al. (Na. 360), mtawanyiko kipande-kipande wenye ukadiriaji wa uwiano wa uwezekano **SEDD** wa Lou, Meng na Ermon (Na. 361\)57, modeli ya kwanza ya lugha ya kodeki kwa usanisi wa usemi wa *zero-shot* kutoka sampuli ya sekunde 3, **VALL-E** ya Wang et al. (Na. 362\)218, kodeki iliyoboreshwa ya sauti **DAC** ya Kumar et al. (Na. 363\)55, modeli ya usemi ya mazungumzo **SpeechGPT** ya Zhang et al. (Na. 364\)240, kisimbaji chenye fremu ya ms 80 kilichoharakishwa mara 2.8, **FastConformer**, cha Rekesh et al. (Na. 365\)171, transducer inayoruka fremu tupu, **Token-and-Duration Transducer (TDT)**, ya Xu, Majumdar na Ginsburg (Na. 366\)79, urekebishaji wa biti-4 **QLoRA** wa Dettmers et al. (Na. 367), upanuzi wa dirisha la RoPE **YaRN** wa Peng et al. (Na. 368\)30 na kitabu cha kiada cha Simon Prince *"Understanding Deep Learning"* (MIT Press, Na. 369\)8.

## **2024**

**Vikoa:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **Umakini uliofichika MLA, usawazishaji wa MoE bila adhabu na mafunzo ya awali yaliyokadiriwa**

Mwaka 2024, mfululizo wa kazi za maabara ya DeepSeek-AI ulichunguza upya usanifu wa umakini na uelekezaji wa wataalamu. Katika **DeepSeekMoE** (arXiv:2401.06066, Na. 370\)29 wataalamu waligawanywa katika mitandao midogo maalum ikiunganishwa na *wataalamu wa pamoja* (*shared experts*) waliotengwa wanaowaka daima. Mnamo Mei, **DeepSeek-V2** (arXiv:2405.04434, vigezo 236B jumla / 21B hai, Na. 371\)50 ilianzisha utaratibu wa **Multi-Head Latent Attention (MLA)**:  
![](images/image301.png)  
Shukrani kwa kumeza matriki za ufunguaji ![](images/image302.png) ndani ya mielekeo ya hoja na pato wakati wa ubashiri, vekta iliyobanwa pekee ![](images/image303.png) yenye vipengele ![](images/image304.png) kwa kila safu ndiyo inayohifadhiwa kwenye kumbukumbu, badala ya 32,768 vya MHA ya vichwa 128, upunguzaji wa kache ya KV wa 98.24% kwa kila safu (na wa 93.3% katika ngazi ya modeli nzima ya V2 dhidi ya DeepSeek 67B nzito)50. Mnamo Desemba, **DeepSeek-V3** (arXiv:2412.19437, vigezo 671B jumla / 37B hai, tokeni 14.8T, Na. 372\)29 iliunganisha **usawazishaji wa mzigo wa wataalamu bila hasara saidizi** kupitia upendeleo unaobadilika ![](images/image305.png) katika uchaguzi wa Top\-![](images/image306.png) (ikiendeleza Loss-Free Balancing ya Wang et al., Na. 373 27), moduli ya msururu ya **Multi-Token Prediction (MTP)** (iliyochochewa awali, mnamo Aprili, na Fabian Gloeckle et al. kutoka Meta, arXiv:2404.19737, Na. 374 64), bomba la kufunika mawasiliano **DualPipe**, na mafunzo thabiti katika usahihi wa **FP8** ndani ya saa milioni 2.788 za H800 GPU (takriban \$5.576M kwa kiwango kilichokadiriwa cha \$2/saa, bila kujumuisha majaribio ya awali ya utafiti na uondoaji vipengele; MMLU 88.5%, MATH-500 90.2%)29. Mapema mnamo Februari, Zhihong Shao et al. waliwasilisha algoriti ya RL bila mkosoaji **GRPO** katika **DeepSeekMath** (arXiv:2402.03300, Na. 375\)53. Sambamba na hilo, Shuming Ma et al. walionyesha uwezekano wa uzito wa thamani tatu ![](images/image307.png) katika **BitNet b1.58** (arXiv:2402.17764, Na. 376\)51, huku mkondo huria wa transfoma nzito ukiongozwa na **Llama 3.1 405B** (Na. 377\)246 na **Qwen2.5** (Na. 378\)247.

### **Uwili wa SSM, Gated DeltaNet, TTT na viboreshaji vya kizazi cha pili**

Kwenye mhimili wa modeli za mifululizo za kujirudia, Tri Dao na Albert Gu walithibitisha katika **Mamba-2** (arXiv:2405.21060, Na. 379\)32 uwili mkali wa kimuundo (**SSD**) kati ya SSMs za uchaguzi zenye mpito wa skela ![](images/image308.png) na umakini wa mstari unaotenganishwa nusu ![](images/image309.png), wakihamisha mafunzo ya SSM kwenda vizuizi vya matriki vya Tensor Cores. Maximilian Beck na Sepp Hochreiter walipanua LSTM yenye malango ya kipeo na kumbukumbu ya matriki ya kovariansi, **mLSTM**, katika **xLSTM** (arXiv:2405.04517, Na. 380\)183; Songlin Yang et al. walisambambisha transfoma ya mstari yenye kanuni ya delta kupitia uwakilishi wa vizuizi wa Householder WY (**DeltaNet**, Na. 381 248) na mnamo Desemba, pamoja na Jan Kautz na Ali Hatamizadeh, waliunganisha kanuni ya delta na upunguzaji unaobadilika wa Mamba-2 katika **Gated DeltaNet** (arXiv:2412.06464, Na. 382\)157:  
![](images/image310.png)  
Mwaka huohuo ulishuhudia **RWKV-5/6 (Eagle & Finch)** ya kujirudia ya matriki ya Bo Peng et al. (Na. 383\)249, mseto wa Mamba–Transformer–MoE **Jamba** wa Opher Lieber et al. (Na. 384\)184, mikondo ya baki ya njia nyingi **Hyper-Connections (HC)** ya Defa Zhu et al. (arXiv:2409.19606, Na. 385\)61 na safu za **Test-Time Training (TTT-Linear / TTT-MLP)** za Yu Sun, Karan Dalal et al. (arXiv:2407.04620, Na. 386\)44, zilizogeuzwa hali iliyofichika yenyewe kuwa *perceptron* ya safu mbili inayofunzwa kwenye muktadha wa jaribio. Katika uboreshaji wa maunzi na nambari ziliibuka **FlashAttention-3** isiyo ya pamoja kwa chipu za Hopper H100 (740 TFLOPs/s katika FP16, Na. 387\)252, kirekebisha-hali **SOAP** cha Nikhil Vyas, Sham Kakade et al. (arXiv:2409.11321, kikiendesha AdamW katika msingi wa vekta za kipekee za matriki za Shampoo, kwa upunguzaji wa zaidi ya 35% katika muda wa mafunzo ya makundi makubwa, Na. 388\)168 na momenti ya matriki yenye uwekaji ulalo **Muon** ya Keller Jordan (Na. 389\)65.

### **MMDiT ya aina nyingi, VAEs za video, REPA na mazungumzo ya njia mbili kamili ya Moshi**

Katika uzalishaji wa picha na video, Patrick Esser et al. katika **Stable Diffusion 3** (arXiv:2403.03206, Na. 390\)174 na timu ya Black Forest Labs katika **FLUX.1** (vigezo 12B, Na. 391\)174 waliimarisha muundo wa mikondo miwili **MMDiT** wenye Rectified Flow. Modeli za mkunjo za video zilibadilishwa na 3D-DiTs za nafasi-muda juu ya 3D-VAEs za kisababishi (ubanaji wa 4×8×8): **CogVideoX** ya Zhuoyi Yang et al. (Na. 392\)255, **Mochi 1** (Na. 393\)254, **HunyuanVideo** ya vigezo bilioni 13 ya Weijie Kong et al. yenye usimbaji wa maelekezo wa MLLM na 3D-RoPE (arXiv:2412.03603, Na. 394\)256 na **LTX-Video** yenye kasi kubwa kutoka Lightricks ikiwa na ubanaji wa 1:192 wa Video-VAE (arXiv:2501.00103, Na. 395\)258. Sihyun Yu et al. waliharakisha mlingano wa transfoma za mtawanyiko zaidi ya **mara 17.5** kwa kupatanisha vipande vilivyofichika na sifa za DINOv2 (**REPA**, arXiv:2410.06940, FID 1.42 kwenye ImageNet 256×256, Na. 396\)36; Subham Sahoo et al. walinyumbulisha kikomo endelevu cha mtawanyiko wa maandishi uliofunikwa katika **MDLM** (arXiv:2406.07524, Na. 397\)222; Adrien Bardes et al. waliwasilisha kisimbaji cha ubashiri wa sifa za video **V-JEPA** (arXiv:2404.08471, Na. 398\)60; na Benjamin Warner et al. waliboresha visimbaji vya maandishi-na-msimbo vya pande mbili hadi dirisha la tokeni 8,192 katika **ModernBERT** (arXiv:2412.13663, ikipishana umakini wa kimataifa na dirisha linaloteleza kwa 1:2, RoPE, GeGLU, *unpadding*, Na. 399\)186.  
Katika mwingiliano wa usemi, Alexandre Défossez et al. kutoka maabara ya Kyutai walitoa **Moshi** na kodeki ya neva ya mtiririko **Mimi** (arXiv:2410.00037, Na. 400\)26, LLM ya kwanza huria ya usemi ya njia mbili kamili yenye ucheleweshaji wa kinadharia wa **ms 160** (ms 200 kwa vitendo, dhidi ya ~ms 230 ya wastani wa mapumziko katika usemi wa binadamu). Kodeki ya Mimi inabana mawimbi ya 24 kHz hadi kiwango cha **12.5 Hz** (hatua ya ms 80) katika vitabu 8 vya misimbo vya RVQ vyenye maingizo 2,048 kila kimoja (**1.1 kbit/s**) kwa unyonyaji wa semantiki ya WavLM katika kitabu cha kwanza cha misimbo, huku mfumo wa kihierarkia wa Temporal Transformer ya 7B na Depth Transformer ndogo ukibashiri sambamba "mazungumzo ya ndani" ya maandishi (*Inner Monologue*) na mitiririko miwili ya sauti bila kugawanya mazungumzo katika zamu26. Safu ya 2024 ilikamilishwa na kisimbaji kisichojirejelea **SenseVoice** (kasi mara 15 kuliko Whisper-Large) na kisanisi **CosyVoice** (FunAudioLLM, Na. 401\)263, **F5-TTS** ya mtiririko (Na. 402\)264, **Fish-Speech** ya hatua mbili (Na. 403\)265, pamoja na vitabu vipya vya kiada vya msingi vya Christopher na Hugh Bishop, *"Deep Learning: Foundations and Concepts"* (Springer, Na. 404\)266, na cha Sebastian Raschka, *"Build a Large Language Model (From Scratch)"* (Manning, Na. 405\)267.

## **2025**

**Vikoa:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **RL ya kufikiri inayothibitishwa, umakini mchache, mHC na modeli za Muon za vigezo trilioni**

Mnamo Januari 2025, kuchapishwa kwa **DeepSeek-R1** (arXiv:2501.12948, iliyochapishwa katika jarida la *Nature* mnamo Septemba 2025, Na. 406\)50 kulionyesha, katika jaribio la **DeepSeek-R1-Zero**, kuwa upanuzi halisi wa ujifunzaji wa uimarishaji wa **GRPO** kwenye kanuni zinazothibitishwa, bila hatua ya awali ya SFT, huunda kwa hiari minyororo mirefu ya kujithibitisha na kutafakari, ikipandisha usahihi kwenye AIME 2024 kutoka 15.6% hadi 71.0%, huku **DeepSeek-R1** kamili ya hatua nyingi ikifikia **79.8% Pass@1 kwenye AIME 2024** na **97.3% kwenye MATH-500**, pamoja na unyonyaji uliofanikiwa wa kufikiri kwenda modeli nzito za 1.5B–70B269. Mnamo Februari, Jingyang Yuan et al. waliwasilisha **Native Sparse Attention (NSA)** (arXiv:2502.11089, ACL 2025 Best Paper, Na. 407\)50, wakigawanya umakini katika matawi yaliyobanwa, ya uchaguzi na ya dirisha la ndani kwa ongezeko la kasi la usimbuzi la hadi mara 11.6 76. Mnamo Desemba ilikuja **DeepSeek-V3.2** (arXiv:2512.02556, Na. 408\)10, iliyojenga ndani ya MLA utaratibu wa **DeepSeek Sparse Attention (DSA)** wenye kiashiria cha haraka (*lightning indexer*) na uchaguzi wa tokeni top\-![](images/image2.png) wa ugumu ![](images/image311.png) (toleo la bajeti kubwa V3.2-Speciale lilionyesha matokeo ya kiwango cha dhahabu katika IMO 2025 na IOI 2025 kulingana na ripoti ya waandishi)10, na kazi ya Zhenda Xie, Shengding Hu et al. kuhusu **Manifold-Constrained Hyper-Connections (mHC)** (arXiv:2512.24880, Na. 409\)2, iliyoelekeza matriki za uchanganyaji wa njia za mkondo wa baki kwenye politopu ya Birkhoff ya matriki za nasibu mara mbili kwa algoriti ya Sinkhorn–Knopp (dhamana ya ![](images/image55.png) na ongezeko la muda la 6.7% pekee katika ![](images/image312.png))2.  
Sambamba na hilo, timu ya Moonshot AI ilionyesha uwezo wa kupanuka wa kiboreshaji cha matriki **Muon** (arXiv:2502.16982, Na. 410\)65 na mnamo Julai ilifunza, kwenye tokeni trilioni 15.5 bila mpigo hata mmoja wa hasara, modeli kinara ya kiwakala ya vigezo trilioni **Kimi K2** (arXiv:2507.20534, vigezo 1.04T jumla / 32.6B hai, wataalamu 8 kati ya 384 \+ 1 wa pamoja, Na. 411\) ikitumia mchanganyiko wa **MuonClip** (mizunguko ya Newton–Schulz \+ kizuizi cha *logit* ya juu zaidi ya umakini **QK-Clip**)66, ikikamilishwa mnamo Oktoba na muundo mseto **Kimi Linear** wenye upunguzaji wa delta wa kila chaneli **KDA** (arXiv:2510.26692, ongezeko la kasi la usimbuzi hadi mara 6 katika muktadha wa 1M, Na. 412\)278. Mpaka huria ulipanuliwa na familia yenye kufikiri kunakodhibitiwa **Qwen3** (hadi 235B-A22B kwenye tokeni 36T, arXiv:2505.09388, Na. 413\)247, modeli asilia za aina nyingi za muunganiko wa mapema **Llama 4 Scout** (109B-A17B, muktadha wa tokeni milioni 10) na **Llama 4 Maverick** (400B-A17B, Na. 414\)280, **GLM-4.5** ya kiwakala (355B-A32B, arXiv:2508.06471, Na. 415\)282 na mseto wa Mamba-2 \+ GQA \+ MoE katika umbizo la NVFP4 **NVIDIA Nemotron 3 Nano** (31.6B-A3.2B, muktadha wa 1M, arXiv:2512.20848, Na. 416\)13.

### **Kina cha kujirudia, kumbukumbu wakati wa ubashiri, LLMs za mtawanyiko na video za MoE**

Mnamo Februari 2025, Jonas Geiping, Tom Goldstein et al. walipanua kufikiri kulikofichika juu ya kina katika modeli **Huginn-0125** (vigezo 3.5B, tokeni 800B, arXiv:2502.05171, Na. 417\)3: mpango wa sandwichi ![](images/image313.png) huendesha mara kwa mara kiini cha safu 4 chenye uanzishaji wa nasibu ![](images/image314.png) na uingizaji upya wa pembejeo ![](images/image315.png) hadi mara ![](images/image316.png) (safu halisi 132), ingawa tafiti za uchunguzi zilizofuata (Lu et al., arXiv:2507.02199) zilionyesha utata wa kutafsiri moja kwa moja mizunguko ya kati iliyofichika kama maandishi na hifadhi ndogo zaidi ya kumbukumbu ya ukweli (MMLU 31.4%) ikilinganishwa na modeli zilizofunzwa kwenye tokeni 4T 187. Mnamo Oktoba, Rui-Jie Zhu et al. (ByteDance) walifunza, kwenye tokeni 7.7T, modeli zenye mizunguko kamili za utokaji unaobadilika **Ouro-1.4B na Ouro-2.6B** (arXiv:2510.25741, Na. 418\)77, ambapo modeli ya 2.6B katika ![](images/image317.png) ilifikia 90.8% kwenye MATH-500 na kulingana na modeli nzito za hadi 12B shukrani kwa uunganishaji wa hatua nyingi wa maarifa, huku Boheng Wu et al. wakiondoa adhabu ya ucheleweshaji wa mfululizo wa mizunguko kwa ratiba ya bomba **Cross-Loop Parallelism** katika **Parallel Loop Transformer (PLT)** (arXiv:2510.24824, Na. 419\)33. Wakati huohuo, Ali Behrouz et al. walibuni kumbukumbu ya neva ya muda mrefu **Titans**, inayosasishwa wakati wa ubashiri kwa mwinuko wenye momenti (arXiv:2501.00663, Na. 420\)288, Tianyuan Zhang et al. walipanua mafunzo ya uzito wa haraka kwa vipande hadi tokeni 1M katika **LaCT** (arXiv:2505.23884, Na. 421\)289, Maximilian Beck na Sepp Hochreiter walitoa **xLSTM 7B** (arXiv:2503.13427, Na. 422\)183, na Bo Peng et al. walitoa **RWKV-7 "Goose"** yenye mageuzi yanayobadilika ya hali ya daraja la chini (arXiv:2503.14456, Na. 423\)236.  
Katika mtawanyiko kipande-kipande wa maandishi ziliibuka **LLaDA-8B** (na toleo lake la MoE 7B-A1B) ya Shen Nie et al., iliyofunzwa kuanzia mwanzo kwa hasara ya ELBO yenye uzito ![](images/image318.png) (arXiv:2502.09992, Na. 424\)35, familia ya kibiashara **Mercury Coder** kutoka Inception Labs yenye kasi ya uzalishaji sambamba ya **tokeni 1,109/s** kwenye H100 (arXiv:2506.17298, Na. 425\)58 na **Dream 7B** ya Jiacheng Ye et al. (arXiv:2508.15487, Na. 426\)294. Katika uzalishaji wa video, timu ya Alibaba ilitoa wazi chini ya leseni ya Apache 2.0 modeli **Wan 2.1** (arXiv:2503.20314, Na. 427\) na **Wan 2.2** (Na. 428\), muundo wa kwanza wa mtawanyiko wa video wenye **kiondoa-kelele cha MoE cha muda chenye wataalamu wawili** (vigezo 27B jumla / 14B hai, kikibadilisha kati ya mtaalamu wa muundo mkuu na mtaalamu wa maelezo laini kwa kizingiti cha SNR bila kuongeza gharama kwa kila hatua, pamoja na modeli fupi **TI2V-5B** yenye ubanaji wa 4×16×16 VAE kwa RTX 4090 moja\)172. Pia zilitolewa **HunyuanVideo 1.5** (vigezo 8.3B, sekunde 75 za uundaji kwenye RTX 4090 katika hali ya unyonyaji hatua, arXiv:2511.18870, Na. 429\)297, mhariri wa ndani ya muktadha na kizalishaji cha vigezo bilioni 32 **FLUX.1 Kontext / FLUX.2** (Mistral-3 24B \+ VAE ya chaneli 128, Na. 430\)174, kisimbaji cha lugha nyingi **SigLIP 2** (arXiv:2502.14786, 85.0% *zero-shot* kwenye ImageNet kwa ViT-g/16, Na. 431\)239, modeli ya ulimwengu wa video yenye upangaji wa roboti **V-JEPA 2** (arXiv:2506.09985, Na. 432\)59 na kisimbaji cha maono cha vigezo bilioni 7 **DINOv3** chenye utaratibu wa **Gram Anchoring** wa kuhifadhi ramani nzito za ugawaji wakati wa mafunzo marefu (arXiv:2508.10104, 55.9 mIoU kwenye ADE20k, Na. 433\)301.  
Katika safu ya sauti, Alibaba iliwasilisha modeli za aina zote **Qwen2.5-Omni** (arXiv:2503.20215, Na. 434\) na **Qwen3-Omni** (arXiv:2509.17765, muundo wa **Thinker–Talker MoE** \+ kisimbaji cha **AuT** cha 12.5 Hz kilichofunzwa kwenye saa milioni 20 za sauti \+ kisimbuzi cha kisababishi cha papo hapo Code2Wav, bila kushuka kwa MMLU ya maandishi, Na. 435\)303. Pamoja nazo zilikuja **Step-Audio** ya vigezo bilioni 130 (arXiv:2502.11946, Na. 436\)306, **LLaMA-Omni2** ya mtiririko (arXiv:2505.02625, Na. 437\)308, kisanisi chenye ukadiriaji wa FSQ **CosyVoice 3** (arXiv:2505.17589, Na. 438\)46, modeli huria za ndani **Kokoro-82M**, **Orpheus-3B** na **Chatterbox**311, kizalishaji cha mazungumzo ya dakika 90 kwenye ![](images/image319.png)\-VAE endelevu **Microsoft VibeVoice** (arXiv:2508.19205, Na. 439\)173, modeli za lugha za sauti endelevu za Kyutai (arXiv:2509.06926, Na. 440\)315, LLM ya sauti **Mistral Voxtral** (arXiv:2507.13264, Na. 441\)316, **NVIDIA Canary-1B-v2 na Parakeet-TDT-0.6B-v3** zenye kasi kubwa sana (arXiv:2509.14128, 3,332.7 RTFx, Na. 442\)229 na **GigaAM-v3**317.

## **2026**

**Vikoa:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **Modeli kinara chache sana, umakini juu ya kina (AttnRes) na uokoaji wa kimataifa wa kache ya KV**

Kufikia Novemba 2026, miundo huria (iliyopangwa kimfumo katika *LLM Architecture Gallery* ya Sebastian Raschka yenye modeli 132 na katika monografia yake *"Build a Reasoning Model (From Scratch)"*, Juni 2026, Na. 445\)1 ilikuwa imehamia kwenye uwashaji mchache sana wa uzito (3–6% kwa kila tokeni) na ubanaji mseto wa umakini. Modeli **DeepSeek V4 Pro** (toleo 0813 la Agosti 2026, leseni ya MIT) ilipanua MoE hadi **vigezo trilioni 1.6 ikiwa na ~49B hai kwa kila tokeni (~3.06%)** na dirisha la tokeni 1M (ikifunzwa kwenye >32T tokeni kwa kiboreshaji cha Muon): muunganiko wa **Compressed Sparse Attention (CSA)** na **Heavily Compressed Attention (HCA)** ulipunguza gharama ya ukokotoaji katika muktadha wa 1M hadi 27% ya FLOPs na kumbukumbu ya kache ya KV hadi 10% ya kiwango cha V3.2 (mapitio yaliyochapishwa na nyaraka za toleo zinaripoti 93–94% kwenye LiveCodeBench, >90% kwenye GPQA Diamond na 62.7 kwenye DeepSWE)31.  
Kufuatia **Kimi K2.5** ya maono-kiwakala (arXiv:2602.02276), timu ya Moonshot AI ilitoa mbinu ya **Attention Residuals (AttnRes)** (arXiv:2603.15031), ambayo hubadilisha mkusanyiko sawa wa mkondo wa baki kwa umakini wa softmax wa kizuizi unaojifunzwa kando ya mhimili wa kina juu ya safu zilizotangulia, na mnamo Julai 2026 ikatoa wazi modeli kinara kubwa zaidi wakati huo ya vigezo trilioni 2.8 **Kimi K3** (arXiv:2607.24653, vigezo 104B hai — wataalamu 16 kati ya 896 wanaoelekezwa \+ 2 wa pamoja, dirisha la 1M, nakala asilia ya MXFP4, Na. 443\)4. Kimi K3 hutumia mpishano wa 3:1 wa safu za mstari za **KDA** (zenye upunguzaji wa logi-sigmoidi uliowekewa kikomo cha chini unaotoshea ndani ya wigo wa BF16 kwenye viini vizito vya matriki vya Tensor Core) na safu za kimataifa za **Gated MLA zisizo na usimbaji wowote wa nafasi (NoPE)**, pamoja na **Normalized LatentMoE** yenye safu ya RMSNorm kabla ya mwelekeo wa juu4. Mfululizo wa MoE kubwa zenye umakini mchache ulikamilishwa na **GLM-5** (arXiv:2602.15763, 744B-A40B, MLA \+ DSA \+ RL ya kiwakala isiyo ya pamoja APRIL, 77.8% kwenye SWE-bench Verified na 50.4 kwenye AA Index v4.0)321, **Tencent Hy4** (770B-A49B, Gated MLA \+ DSA yenye IndexCache mtambuka wa safu na miunganisho ya juu ya njia 4 iHC)1 na **Meta Muse Spark Open** (816B-A42B)1.  
Katika ncha ya mifumo fupi ya ndani, **Google Gemma 4** (arXiv:2607.02770, Apache 2.0, ukubwa wa E2B, E4B, 12B Unified, 26B-A4B MoE na 31B Dense) ilianzisha mifumo mitatu ya kimuundo kwa wakati mmoja: majedwali ya vipachiko ya safu-kwa-safu, **Per-Layer Embeddings (PLE)**, katika modeli ndogo; **mwelekeo usio na kisimbaji kabisa (Encoder-Free)** wa vipande ghafi vya sauti vya ms 40 na vipande vya picha moja kwa moja ndani ya kisimbuzi katika 12B Unified; na **utumiaji upya wa funguo kama thamani (![](images/image320.png))** pamoja na mzunguko wa sehemu, ![](images/image67.png)**\-RoPE (![](images/image321.png))**, katika safu za umakini za kimataifa (uwiano wa ndani-kwa-kimataifa wa 5:1), jambo lililopunguza kache ya KV ya kimataifa kwa **37.5%**73. Licha ya alama za juu kwenye vipimo vya hisabati na sayansi (89.2% kwenye AIME 2026 na 84.3% kwenye GPQA Diamond kwa 31B katika hali ya Thinking), kumbukumbu huru ya Artificial Analysis v5.0.1 ilibainisha kuwa modeli ya 31B inabaki nyuma ya mifumo mikubwa ya vigezo trilioni kwenye matukio changamano ya kiwakala ya hatua nyingi324.

### **Mseto wa 3:1 (Qwen 3.8, Nemotron 3/3.5), Mamba-3, FlashAttention-4 na modeli za mtawanyiko zenye mizunguko**

Uunganishaji wa kumbukumbu ya matriki ya mstari na umakini kamili mchache ulijikita katika **Alibaba Qwen 3.8-27B** (Agosti 2026, Apache 2.0, muundo mzito wa VLM wa safu 64: vizuizi 16 vya safu 3 za **Gated DeltaNet** na safu 1 ya **Gated Attention**, sambamba na modeli iliyofungwa/kinara ya 2.4T-A95B Qwen 3.8-Max)11. Safu 48 za Gated DeltaNet huhifadhi matriki tuli za hali za vichwa 48 vya thamani ![](images/image322.png), zikichukua **MiB 72.0 thabiti katika BF16** (**MiB 144.0 / MB 151.0 katika FP32**) katika urefu wowote wa mfuatano, ilhali safu 16 za Gated Attention zinahitaji kumbukumbu ya kache ya KV ndogo mara nne kuliko transfoma yenye usawa ya safu 64 30. Katika familia ya **NVIDIA Nemotron 3 Super** (120B-A12B, arXiv:2604.12374), **Nemotron 3 Ultra** (550B-A55B, safu 108, arXiv:2606.15007) na **Nemotron 3.5 Super & Lightning** (arXiv:2610.38095), mseto wa Mamba-2 \+ GQA unaunganishwa na **LatentMoE** (![](images/image323.png)) na mchoraji wa kujirudia wa MTP kwa usimbuzi wa kubahatisha katika miktadha ya hadi tokeni 1M 27.  
Viini vya msingi vya SSM na umakini vyenyewe vilipata sasisho la msingi. Aakash Lahoti, Tri Dao, Albert Gu et al. waliwasilisha **Mamba-3** (arXiv:2603.15569, ICLR 2026\)32: mpito kwenda **ugawaji wa kipeo-trapezoidi** wenye usahihi wa daraja la pili ![](images/image324.png) uliondoa hitaji la mkunjo wa nje wa 1D, **mipito ya hali yenye thamani changamano** (sawa na mzunguko wa **RoPE** unaotegemea pembejeo) iliwezesha kufuatilia usawa (*Parity*) kwa usahihi wa 100%, na **uundaji wa MIMO** wa daraja-![](images/image11.png) ulipandisha ukali wa hesabu wa usimbuzi mara 4 bila kuongeza ucheleweshaji, ukilinganisha hali ![](images/image325.png) na ![](images/image326.png) ya awali329. Ali Hatamizadeh, Yejin Choi na Jan Kautz walitenganisha malango ya kufuta na kuandika katika **Gated DeltaNet-2** (arXiv:2605.22791)248, na maabara ya Tri Dao ilitoa **FlashAttention-4** (arXiv:2603.05451) kwa upanuzi usio linganifu wa viongeza-kasi vya **NVIDIA Blackwell (B200/GB200)**: uigaji wa kipolinomia wa kipeo kwenye vitengo vya FMA na **urukaji wenye masharti wa urekebishaji upya wa online-softmax** katika ![](images/image327.png) ulitoa 1,600 TFLOPs/s (71% ya kilele), huku kuandika kiini katika **CuTe-DSL** ya Python kukipunguza muda wa kukusanya (*compilation*) mara 20–30 ikilinganishwa na violezo vya C++223. Katika makutano ya mizunguko na mtawanyiko, Sanghyun Lee et al. walibuni **Looped Diffusion Language Models (LoopMDM)** (arXiv:2605.26106, NeurIPS 2026), wakizungusha safu za awali-kati za LM ya mtawanyiko uliofunikwa kwa kuokoa hadi **mara 3.34 za FLOPs za mafunzo**188 (ikiendelezwa zaidi katika **Looped UDLMs**, arXiv:2610.30066 56); pia zilitolewa tafiti za ukomo wa mwandishi-msimbo wa 7B **LoopCoder-v2 (PLT-7B)** (arXiv:2606.18023)38, **Hyperloop Transformers** (arXiv:2604.21254)334, **LoopFold** (arXiv:2610.35556)194 na modeli huria ya MoE yenye mizunguko **Inkling 2 Mini** (Thinking Machines Lab, 26.4B-A3.4B, mikondo 3 kupitia safu za kati \+ AttnRes)197.

### **Usanisi wa pamoja wa sauti-video LTX-2.5 na mawakala wa sauti wa njia mbili kamili wenye zana**

Katika video zalishi, Lightricks ilichapisha **LTX-2** (arXiv:2601.03233, DiT ya mikondo miwili isiyo linganifu yenye mkondo wa video wa 14B na 3D-RoPE na mkondo wa sauti wa 5B na 1D-RoPE, ikiunganishwa na umakini mtambuka wa pande mbili juu ya muda)335 na mnamo Agosti 2026 ikatoa **LTX-2.5** ya vigezo bilioni 22 (kisimbaji cha maandishi Gemma 4 12B, uzalishaji wa video iliyosawazishwa hadi 4K na urefu hadi sekunde 20 pamoja na sauti ya stereo ya 24 kHz katika mkondo mmoja, muendelezo wa matukio mengi na udhibiti wa IC-LoRA)258, huku katika uzalishaji wa picha transfoma iliyotenganishwa **DDT-XL/2** ya Wang et al. (CVPR 2026, arXiv:2504.05741) ikishusha FID kwenye ImageNet 256×256 hadi **1.26**219. Katika usemi wa njia mbili kamili, timu ya NVIDIA iliwasilisha **PersonaPlex 7B** (arXiv:2602.06053, maelekezo mseto ya jukumu na sampuli ya sauti yaliyobandikwa katika muktadha juu ya muundo wa Moshi \+ Mimi: uhalisia DMOS **3.90 ± 0.15** na mfanano wa uigaji sauti SSIM **0.57**)68 na **NemotronLabs VoiceChat** (arXiv:2609.21967, modeli ya kwanza huria ya Full-Duplex STS yenye Tool Calling asilia, unukuzi saidizi wa RNN-T, ushughulikiaji wa 100% wa ukatizaji na 93% ya uendelezaji wa usemi baada ya viitikio vya msikilizaji)69. Safu ya sauti ya mtiririko ilikamilishwa na **Qwen3-TTS** (arXiv:2601.15621, tawi la kisababishi la 12.5 Hz lenye MTP ya vitabu 16 vya misimbo na ucheleweshaji wa pakiti ya kwanza wa takriban **ms 97–100**) na **Qwen-Audio-3.0-TTS** (arXiv:2607.23938)54, **Qwen3.5-Omni** (arXiv:2604.15804, upatanisho wa ARIA)342, **Fish Audio S2-Pro** (arXiv:2603.08823, TTFA ~ms 100, RTF 0.195) na **Drama 3** (arXiv:2610.18010)158, **Kyutai Pocket TTS** (vigezo 100M, MIT), inayoendeshwa kwa kasi mara 6 kuliko muda halisi kwenye viini viwili vya CPU ya kompyuta mpakato344, **Mistral Voxtral Realtime** ya mtiririko (arXiv:2602.11298, ucheleweshaji wa ms 480)345, **GigaAM Multilingual** (arXiv:2607.10371, Interspeech 2026\)346 na **Nemotron 3.5 Transcribe** ya matawi mawili (TDT \+ kitenganishi wasemaji Sortformer)348.

## **2027**

**Vikoa:** Attention/LLM Loops/SSM Diffusion Video Optimization  
Programu ya utafiti ya **2027**, iliyothibitishwa kufikia Novemba 2026 kupitia machapisho yaliyokubaliwa ya mikutano ya majira ya baridi–masika **WACV 2027**, **AAAI / IAAI 2027**, **WSDM 2027**, **DATE 2027** na korpasi huria ya tathmini ya wenzao ya mawasilisho 37,028 ya **ICLR 2027** kwenye OpenReview, inalenga muunganiko wa kinadharia wa mifumo zalishi na kuondoa kasoro nyeti za awamu za kinambari za mitandao mseto na yenye mizunguko15. Katika makala iliyokubaliwa katika WACV 2027 ya Amandeep Kumar, Nithin Nair na Vishal Patel, *"Scale-wise VAR is Secretly Discrete Diffusion"* (Na. 444\)17, inathibitishwa kwa ukali kuwa modeli za ubashiri unaojirejelea wa kipimo kinachofuata za maono (VAR) zinalingana kiutendaji na mtawanyiko kipande-kipande uliofunikwa wa kipimo-kwa-kipimo katika nafasi iliyofichika ya vipimo vingi. Makala za WACV 2027 na AAAI/IAAI 2027 pia zinawasilisha transfoma zilizofunikwa za video kwa ugawaji wa muda mrefu **LVMT** (Norouzi et al.)16, mipango ya mtiririko wa hatua moja (arXiv:2608.09579), visimbuzi vya mtawanyiko **PixCell** (arXiv:2611.01141), upendeleo wa kimuundo wa umakini (arXiv:2611.04657) na miundo ya kiviwanda ya utafutaji wenye mamlaka uliowekewa mipaka (arXiv:2611.20398)19.  
Mifumo mitatu ya msingi ya kizazi kijacho ilibainishwa katika korpasi ya tathmini ya ICLR 2027. Kwanza, uchambuzi wa ubanaji wa kache ya KV kwa vipande (*"Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression"*) ulionyesha kuwa katika modeli za daraja la DeepSeek-V4, usahihi wa kurejesha ukweli hutofautiana hadi **pointi 40 za asilimia** kutegemea awamu ya nafasi ya tokeni ikilinganishwa na mipaka ya dirisha la ubanaji, kutokana na kuibuka kwa vichwa vilivyobobea kwenye awamu15. Pili, kazi kuhusu uthabiti wa kinambari wa mkondo wa nyuma wa umakini (OpenReview:LJvGaCWmFh) ilibaini kuwa milipuko ya baadaye ya mwinuko katika mafunzo kwa **BF16 FlashAttention-3** inasababishwa na ukadiriaji wa BF16 unaokiuka sheria halisi ya uhifadhi ya jumla ya miinuko ya safumlalo ya softmax (kosa la kati la mwinuko wa hoja 219%), na ikapendekeza marekebisho ya kiini cha nyuma yanayopunguza kosa hadi **0.34% / 0.37%** (kiwango cha FP32) kwa gharama ya 4.7% pekee kwa kila hatua352. Tatu, zifuatazo zilipendekezwa: **Variable-Width ("Hourglass") Transformers** zinazopungua upana katikati, **Matryoshka Language Model Suites** zilizowekwa ndani kwa ndani (kuokoa 36% ya ukokotoaji wa mafunzo kwa familia ya ukubwa) na mbinu ya **SafeBridge** ya kupatanisha usalama wa modeli zenye mizunguko katika kina chote cha kujirudia, kama jibu kwa ugunduzi kuwa kupunguza nusu ya idadi ya mizunguko wakati wa ubashiri katika Ouro na Huginn huhifadhi usahihi wa 89% kwenye GSM8K lakini huharibu vekta ya kukataa inayoundwa baadaye, ikiongeza udhaifu kwa maombi yenye madhara mara 5.3–9.9 15.

## **Kiambatisho A. Majedwali ya muhtasari wa miundo, vipimo linganishi, takwimu na hazina**

### **Jedwali A.1. Jedwali kamili la kihistoria la miundo na mifumo (1958–2027, hatua ya mwaka mmoja)**

| Mwaka | Kikoa / Lebo | Muundo / algoriti kuu | Utaratibu mkuu wa kihisabati | Hatua muhimu, waandishi na nambari ya Marejeleo |
| :---- | :---- | :---- | :---- | :---- |
| **1958** | Foundations | Perceptron Mark I | Uso wa utenganishaji ![](images/image328.png), marekebisho ya makosa | Rosenblatt (Na. 1), von Neumann (Na. 2\) |
| **1959** | Encoder Foundations | Pandemonium; dama ya TD; nyanja za upokeaji za V1 | Uchaguzi sambamba ![](images/image82.png); tofauti ya muda ya tathmini ya nafasi | Hubel & Wiesel (Na. 3), Selfridge (Na. 4), Samuel (Na. 5\) |
| **1960** | Foundations Optimization | ADALINE / kanuni ya LMS; Mwinuko ambatanishi | Kanuni ya delta ![](images/image329.png); ODEs endelevu ambatanishi | Widrow & Hoff (Na. 6), Kelley (Na. 7\)7 |
| **1961** | Loops Memory | Die Lernmatrix; Milinganyo ya kumbukumbu | Kumbukumbu ya matriki ya ushirikiano tofauti ![](images/image89.png) | Steinbuch (Na. 8\)91, Caianiello (Na. 9\) |
| **1962** | Foundations Encoder | Nadharia ya mlingano wa perceptron; MADALINE | Mpaka wa makosa ![](images/image330.png); seli sahili na changamano za gamba | Novikoff (Na. 10\)93, Hubel & Wiesel (Na. 14\) |
| **1963** | Foundations Optimization | Picha ya jumla (SVM ya mstari) | Uso wa utenganishaji wenye ukingo mkubwa zaidi ![](images/image331.png) | Vapnik & Lerner (Na. 15\)98 |
| **1964** | Optimization Foundations | Mbinu ya momenti ya Polyak; Chaguo-msingi za uwezo | Mpira mzito ![](images/image332.png); hila ya kiini; AD ya mbele | Polyak (Na. 18\)101, Aizerman et al. (Na. 19), Wengert (Na. 20\) |
| **1965** | Foundations | MLPs za kwanza za kina; Nadharia ya Cover | Uchaguzi wa safu-kwa-safu wa polinomiali za Kolmogorov–Gabor; idadi ya migawanyo ![](images/image333.png) | Ivakhnenko & Lapa (Na. 21\)7, Cover (Na. 22\) |
| **1966** | Optimization Foundations | Kupunguza hatari ya wastani katika ujifunzaji | Makadirio ya nasibu ![](images/image121.png) | Tsypkin (Na. 25\)106, Braverman (Na. 26\) |
| **1967** | Foundations Optimization | SGD ya safu nyingi ya mwisho-hadi-mwisho; Sinkhorn–Knopp | Kushuka kwa mwinuko katika mtandao wa safu 5; mwelekeo wa matriki za nasibu mara mbili | Amari (Na. 28\)21, Sinkhorn & Knopp (Na. 30\)61 |
| **1968** | Foundations Loops | GMDH; Mitandao ya Outstar; Nadharia ya VC | Udhibiti wa kina kwa uthibitishaji; milinganyo ya unyumbufu STM/LTM | Ivakhnenko (Na. 31), Grossberg (Na. 32), Vapnik (Na. 33\) |
| **1969** | Foundations Encoder | Mipaka ya perceptrons; ReLU ya analogi | Kutotenganishika kwa XOR kwa safu moja; kirekebishaji cha safu nyingi ![](images/image334.png) | Minsky & Papert (Na. 34), Bryson & Ho (Na. 35), Fukushima (Na. 36\)85 |
| **1970** | Foundations Optimization | Unyumbulishaji wa kiotomatiki wa hali ya nyuma; BFGS | Kanuni halisi ya mnyororo kwenye grafu ![](images/image335.png); karibu-Newton | Linnainmaa (Na. 37\)113, BFGS (Na. 38\) |
| **1971** | Foundations Memory | Mtandao wa GMDH wa safu 8; Nadharia ya Archicortex | Mtandao wa kina wa kipolinomia; kumbukumbu chache ya ushirikiano ya hipokampasi | Ivakhnenko (Na. 40\)115, Marr (Na. 41\) |
| **1972** | Loops Memory | Mtandao wa Amari–Hopfield; Makundi ya Wilson–Cowan | Vivutio vya kujirudia ![](images/image336.png); mizunguko ya kikomo ya E–I | Amari (Na. 42\)115, Kohonen (Na. 43), Wilson & Cowan (Na. 46\)120 |
| **1973** | Encoder Loops | Kujipanga-binafsi kwa gamba la V1; Mitandao ya shunting | Kanuni ya ushindani ya Hebb yenye urekebishaji wa ![](images/image137.png) wa uzito; utofauti wa kugawanya | von der Malsburg (Na. 47\)123, Grossberg (Na. 48\) |
| **1974** | Foundations Loops | Backprop kwa mitandao ya neva; Modeli ya spin ya ubongo | Mrejesho wa kimienendo wa vinyumbuo; usambazaji wa Ising wenye joto | Werbos (Na. 50\)123, Little (Na. 51\)127 |
| **1975** | Encoder Memory | Cognitron; CMAC; SK spin glass | Uzuiaji wa kugawanya wa safu; usimbaji wa hashi wa ndani; Hamiltonian ya SK | Fukushima (Na. 52\)122, Albus (Na. 53), SK (Na. 54\) |
| **1976** | Optimization Loops | Reverse AD iliyochapishwa (BIT); Mtangulizi wa ART | Upanuzi wa Taylor wenye uwiano wa kumbukumbu; mtanziko wa uthabiti–unyumbufu | Linnainmaa (Na. 56\)23, Grossberg (Na. 57\) |
| **1977** | Loops Optimization | Brain-State-in-a-Box (BSB); Algoriti ya EM | Vivutio katika kiubu-kuu ![](images/image337.png); mpaka wa chini wa uwezekano wa vigezo vilivyofichika | Anderson et al. (Na. 59\)122, Dempster et al. (Na. 62\) |
| **1978** | Memory Foundations | Uwezo wa kumbukumbu ya sinapsi; Kigezo cha BIC | Upanuzi wa uwezo wa kumbukumbu ![](images/image146.png) kulingana na idadi ya sinapsi | Little & Shaw (Na. 63\)127, Schwarz (Na. 64\) |
| **1979** | Encoder | Neocognitron (chapisho asili) | Msururu wa nyuso za pamoja za seli za ![](images/image74.png) (mkunjo) na seli za ![](images/image147.png) (ujumuishaji) | Fukushima (Na. 67\)86 |
| **1980** | Encoder Optimization | Neocognitron (kimataifa); Mpaka wa Baur–Strassen | Kutobadilika kwa msogeo kupitia msururu ![](images/image338.png); makadirio ya ugumu wa mwinuko ![](images/image339.png) | Fukushima (Na. 69\)129, Baur & Strassen (Na. 71\) |
| **1981** | Memory Loops | Uwakilishi uliosambazwa; RL ya ushirikiano | Kichocheo shirikishi cha sifa; mwinuko wa utafutaji kwa uimarishaji | Hinton & Anderson (Na. 72), Barto et al. (Na. 74\) |
| **1982** | Loops Encoder | Mtandao wa Hopfield; Ramani za Kohonen (SOM); Kanuni ya Oja | Chaguo-msingi la Lyapunov ![](images/image340.png); ujifunzaji wa kitopografia; PCA ya neva | Hopfield (Na. 75), Werbos (Na. 76), Kohonen (Na. 77), Oja (Na. 78\) |
| **1983** | Optimization Loops | Mbinu iliyoharakishwa ya Nesterov; Simulated annealing | Mshuko bora ![](images/image161.png) katika nukta ya mbele; Actor–Critic RL | Nesterov (Na. 81\)143, Kirkpatrick (Na. 82), Barto (Na. 83\) |
| **1984** | Foundations Diffusion | Ujifunzaji wa PAC; Hopfield endelevu; Kichukua-sampuli cha Gibbs | Ujifunzaji wa kipolinomia ![](images/image341.png); utulivu wa MCMC kwenye nyanja za MRF | Valiant (Na. 84\)147, Hopfield (Na. 85), Geman (Na. 86\) |
| **1985** | Foundations Diffusion | Mashine ya Boltzmann; Minyumbuliko huru ya Backprop | Mwinuko wa tofauti ya mahusiano ya awamu ![](images/image342.png) | Ackley, Hinton & Sejnowski (Na. 88\)150, LeCun (Na. 89\) |
| **1986** | Foundations Loops | MLP \+ Backpropagation; RBM (Harmonium); Jordan RNN | Mwinuko wa mnyororo wa uwakilishi uliofichika ![](images/image343.png); nishati ya pande mbili bila mizunguko | Rumelhart, Hinton & Williams (Na. 92), Smolensky (Na. 94), Jordan (Na. 95\) |
| **1987** | STT Loops | TDNN; Fast Weights; Rundo la visimbaji-visimbuzi | Mkunjo wa 1D juu ya muda kwa usemi; nyongeza nyumbufu ya uzito wa kimuktadha | Waibel (Na. 97), Hinton & Plaut (Na. 98), Ballard (Na. 99), Pineda (Na. 101\) |
| **1988** | Encoder Optimization | 2D CNN na backprop; Mitandao ya RBF; Ujifunzaji wa TD(![](images/image180.png)) | Mkunjo wa vipimo viwili kwa ujifunzaji unaoongozwa na makosa; ujenzi-binafsi wa baki la Bellman | Zhang (Na. 102\)20, Broomhead (Na. 103), Sutton (Na. 104\) |
| **1989** | Encoder Foundations | Mtandao wa mkunjo wa LeCun (USPS); Nadharia ya ukadiriaji | Backprop ya mwisho-hadi-mwisho kupitia viini vya 2D vyenye hatua; msongamano wa MLPs katika ![](images/image344.png); Q-learning | LeCun et al. (Na. 107), Cybenko (Na. 108), Hornik (Na. 109), Watkins (Na. 111\) |
| **1990** | Loops Optimization | Mtandao wa Elman (Simple RNN); BPTT; Optimal Brain Damage | Muktadha uliofichika ![](images/image345.png); upunguzaji kwa ulalo wa Hessian | Elman (Na. 114), Werbos (Na. 115), LeCun et al. (Na. 116), Schmidhuber (Na. 117\) |
| **1991** | MoE Loops Attention | Mchanganyiko wa Wataalamu; Kutoweka kwa mwinuko; Fast Weights | Mtandao wa malango ![](images/image346.png); uchambuzi wa ![](images/image347.png); umakini-binafsi wa mstari | Jacobs et al. (Na. 119), Hochreiter (Na. 120), Schmidhuber (Na. 121\)22 |
| **1992** | Optimization Loops | REINFORCE; Kibana-historia cha neva; Wastani wa Polyak | Mwinuko wa sera ![](images/image348.png); unyonyaji maarifa wa RNN; wastani wa njia ya SGD | Williams (Na. 124), Schmidhuber (Na. 125), Polyak & Juditsky (Na. 126\) |
| **1993** | Encoder Foundations | Mitandao pacha (Siamese); MDL ya mabadiliko; Mpaka wa Barron | Minara ya kipimo yenye uzito wa pamoja; nishati huru ya uzito; upunguzaji wa OBS | Bromley & LeCun (Na. 129), Hinton & van Camp (Na. 130), Barron (Na. 131\) |
| **1994** | Loops MoE | Nadharia ya utegemezi wa muda mrefu; MoE ya kihierarkia | Kutooana kwa uhifadhi thabiti na mwinuko katika RNNs; kiendeshaji ![](images/image349.png) katika ![](images/image198.png) | Bengio et al. (Na. 133), Jordan & Jacobs (Na. 134), Pearlmutter (Na. 135\) |
| **1995** | Foundations Diffusion | Mashine ya Helmholtz (Wake–Sleep); SVM ya ukingo laini | Jozi ya kizalishaji/mtandao wa ubashiri ![](images/image350.png); ukuzaji wa taarifa ya pamoja | Hinton et al. (Na. 137), Cortes & Vapnik (Na. 139), Bishop (Na. 141\) |
| **1996** | Encoder Foundations | Usimbaji mchache wa V1; Kikomo cha Gaussian cha upana usio na kikomo | Ujenzi upya wa ![](images/image137.png) kwa kamusi iliyojaa; mlingano wa ![](images/image202.png) kuelekea NNGP | Olshausen & Field (Na. 142), Neal (Na. 143), Goller & Küchler (Na. 144\) |
| **1997** | Loops Memory | LSTM; RNN ya pande mbili (BiRNN); Vima tambarare vya chini | Seli ya nyongeza ![](images/image203.png) (CEC); matawi ya mbele na nyuma ya muda | Hochreiter & Schmidhuber (Na. 146), Schuster & Paliwal (Na. 147\) |
| **1998** | Encoder Optimization | LeNet-5; Mwinuko asilia wa Amari | Msururu wa Conv–Pool–FC \+ mtandao wa transfoma ya grafu; kipimo cha Fisher ![](images/image351.png) | LeCun et al. (Na. 150), Amari (Na. 152), Sutton & Barto (Na. 153\) |
| **1999** | Loops Foundations | Lango la kusahau la LSTM; Ufafanuzi wa matriki usio hasi NMF | Uwekaji upya wa kuzidisha ![](images/image352.png); sifa za nyongeza ![](images/image212.png) | Gers, Schmidhuber & Cummins (Na. 155\)155, Lee & Seung (Na. 156\) |
| **2000** | Loops Foundations | Peephole LSTM; Softplus; Ujifunzaji wa nyuso (Isomap/LLE) | Kuunganisha seli ![](images/image214.png) na malango; kichochezi laini ![](images/image353.png) | Gers et al. (Na. 158, 159), Dugas et al. (Na. 160), Tenenbaum (Na. 161\) |
| **2001** | Loops Encoder | Echo State Networks (ESN); Conditional random fields (CRF) | Hifadhi inayofifia ![](images/image354.png); usawazishaji wa kimataifa wa njia ![](images/image355.png) | Jaeger (Na. 163), Lafferty et al. (Na. 164), Hastie et al. (Na. 165\) |
| **2002** | Diffusion Foundations | Mchepuko linganishi (CD\-![](images/image2.png)); Perceptron yenye muundo | Makadirio ya MCMC ya hatua moja ya mwinuko wa RBM kutoka data; maktaba ya Torch | Hinton (Na. 166), Collins (Na. 168), Collobert et al. (Na. 169\) |
| **2003** | Foundations Attention/LLM | Modeli ya lugha ya uwezekano ya neva (NPLM) | Vipachiko vizito vya maneno vinavyojifunzwa ![](images/image356.png); upotoshaji nyumbufu kwa CNNs | Bengio et al. (Na. 170), Simard et al. (Na. 171), MacKay (Na. 172\) |
| **2004** | Optimization Foundations | Uharakishaji wa kwanza wa GPU wa mitandao ya neva; nadharia ya ![](images/image137.png) dhidi ya ![](images/image226.png) | Shughuli za matriki katika *shaders* za GPU (20×); ugumu wa kilogarithmu ![](images/image137.png) | Oh & Jung (Na. 173), Ng (Na. 174), Welling et al. (Na. 175\) |
| **2005** | Diffusion STT Foundations | Score Matching; BiLSTM kwa usemi; Mitandao ya neva ya grafu (GNN) | Ukadiriaji wa ![](images/image357.png) bila chaguo-msingi la mgawanyo ![](images/image229.png); Softmax ya kihierarkia | Hyvärinen (Na. 176\)163, Graves (Na. 177), Gori et al. (Na. 179\) |
| **2006** | STT Foundations | CTC; Mitandao ya imani ya kina (DBN) na visimbaji-visimbuzi | Ujumlishaji wa upatanisho na alama tupu ![](images/image235.png); rundo la safu-kwa-safu la RBMs | Graves et al. (Na. 181), Hinton et al. (Na. 182, 183), Bishop (Na. 185\) |
| **2007** | Foundations Optimization | Uswazishaji wa SGD kwenye data kubwa; Rundo la visimbaji-visimbuzi | Ubora wa SGD ya daraja la kwanza chini ya kikomo cha muda wa ukokotoaji | Bengio et al. (Na. 186), Bottou & Bousquet (Na. 187), Mnih (Na. 188\) |
| **2008** | Encoder Diffusion | Visimbaji-visimbuzi vya kuondoa kelele (DAE); CNN-NLP iliyounganishwa | Ujenzi upya wa ![](images/image241.png) safi kutoka ![](images/image358.png) yenye kelele; vipachiko vya kazi nyingi; t-SNE | Vincent et al. (Na. 190), Collobert & Weston (Na. 191), t-SNE (Na. 192\) |
| **2009** | Encoder Optimization | ImageNet; Ujifunzaji wa kina kwenye CUDA; Curriculum Learning | Upanuzi hadi picha 14M na CUDA (70×); ratiba ya ugumu | Deng et al. (Na. 193), Raina, Madhavan & Ng (Na. 194), Bengio (Na. 195\) |
| **2010** | Foundations Optimization | Uanzishaji wa Xavier; ReLU katika mitandao ya kina; RNNLM; NCE | Uhifadhi wa mtawanyiko ![](images/image359.png); mstari wa vipande ![](images/image152.png); Theano | Glorot & Bengio (Na. 198), Nair & Hinton (Na. 199), Mikolov (Na. 200\) |
| **2011** | Optimization Diffusion | AdaGrad; Denoising Score Matching (DSM); CD-DNN-HMM | Skela ya kila kuratibu ![](images/image360.png); ulinganifu wa DAE na ![](images/image361.png) | Duchi et al. (Na. 204), Vincent (Na. 205\)166, Seide et al. (Na. 208\) |
| **2012** | Encoder STT | AlexNet; RNN-Transducer (RNN-T); Dropout; RMSProp | CNN ya kina ya GPU yenye ReLU na Dropout; kimiani cha pamoja cha Joiner ![](images/image253.png) kwa ASR ya mtandaoni | Krizhevsky et al. (Na. 210\)167, Graves (Na. 211), Hinton (Na. 212\) |
| **2013** | Encoder Diffusion | Variational Autoencoder (VAE); Word2Vec; NiN; DQN | Mpaka wa chini wa ELBO \+ urekebishaji upya ![](images/image362.png); Skip-Gram linganishi | Kingma & Welling (Na. 217), Mikolov (Na. 219), Lin (Na. 220), Mnih (Na. 222\) |
| **2014** | Attention Diffusion | Seq2Seq \+ Umakini wa Bahdanau; GRU; GAN; Kiboreshaji Adam | Upatanisho laini wa muktadha ![](images/image363.png); minimax ![](images/image364.png); momenti zinazobadilika | Sutskever (Na. 225), Bahdanau (Na. 226), Cho (Na. 227), GAN (Na. 229), Adam (Na. 230\) |
| **2015** | Foundations Diffusion | ResNet \+ Kaiming Init; BatchNorm; U-Net; Mtawanyiko | Njia ya mkato ya utambulisho ![](images/image365.png); kisimbaji-kisimbuzi cha kuruka; ugeuzaji wa mnyororo wa Markov | He et al. (Na. 237), Ioffe (Na. 239), U-Net (Na. 240), Sohl-Dickstein (Na. 241\) |
| **2016** | TTS Loops Foundations | LayerNorm; Pre-LN ResNet; ACT; GELU; WaveNet | Urekebishaji wa kanuni juu ya sifa za tokeni; lango linalojifunzwa la kusimamisha mzunguko; mikunjo iliyopanuliwa | Ba (Na. 249), He (Na. 250), Graves (Na. 251), GELU (Na. 252), WaveNet (Na. 253\) |
| **2017** | Attention/LLM MoE TTS | Transformer ya kawaida; Sparse MoE; VQ-VAE; AdamW; PPO | ![](images/image366.png); uelekezaji wa Top\-![](images/image306.png); kitabu kipande-kipande cha misimbo; kupungua kwa uzito kulikotenganishwa | Vaswani (Na. 260), Shazeer (Na. 261), VQ-VAE (Na. 262), AdamW (Na. 265), PPO (Na. 266\) |
| **2018** | Encoder LLM Loops | BERT; GPT-1; Universal Transformer; Neural ODE; InfoNCE; Shampoo | MLM ya pande mbili dhidi ya AR ya kisababishi; mzunguko wa transfoma na ACT; kina endelevu | Devlin (Na. 274), Radford (Na. 273), Dehghani (Na. 275), Chen (Na. 276), Shampoo (Na. 282\) |
| **2019** | Attention/LLM Loops TTS | GPT-2; RMSNorm; MQA; DEQ; FastSpeech; NCSN; ZeRO/Megatron | Urekebishaji wa kanuni bila msogeo; kichwa kimoja cha KV; nukta tuli iliyojificha ![](images/image178.png); kidhibiti urefu | Radford (Na. 285), RMSNorm (Na. 286), MQA (Na. 287), DEQ (Na. 288), FastSpeech (Na. 292\) |
| **2020** | LLM Diffusion STT | GPT-3 & Sheria za Upanuzi; SwiGLU; Linear Attn; DDPM/SDE; ViT; Conformer | FFN yenye malango; kiini ![](images/image367.png); hasara ya kelele ![](images/image368.png); vipande 16×16; mseto wa Conv+Attn | Brown (Na. 300), SwiGLU (Na. 301), DDPM (Na. 303), ViT (Na. 306), Conformer (Na. 307\) |
| **2021** | LLM Loops/SSM TTS | RoPE; ALiBi; Switch MoE; LoRA; CLIP; S4; VITS; SoundStream; LDM | Mzunguko changamano ![](images/image369.png); adapta ![](images/image370.png) ya daraja ![](images/image371.png); NPLR SSM; kodeki ya sauti RVQ; mtawanyiko katika VAE | RoPE (Na. 316), LoRA (Na. 319), CLIP (Na. 320), S4 (Na. 324), SoundStream (Na. 327), LDM (Na. 331\) |
| **2022** | LLM Diffusion STT | FlashAttention; Chinchilla; DiT; Flow Matching / Rectified Flow; Whisper | Kugawanya katika SRAM kwa online softmax; ![](images/image372.png); transfoma adaLN-Zero; ODEs zilizonyooka ![](images/image373.png) | Dao (Na. 332), Chinchilla (Na. 334), Rectified Flow (Na. 338), DiT (Na. 341), Whisper (Na. 342\) |
| **2023** | LLM Loops/SSM STS | GQA; vLLM; Mixtral 8x7B; Mamba (S6); RWKV/RetNet; SigLIP; VALL-E; TDT; DPO | KV ya vikundi; ![](images/image58.png) inayotegemea pembejeo; hasara ya sigmoidi; kuruka fremu kwa muda | GQA (Na. 347), Mamba (Na. 356), SigLIP (Na. 358), VALL-E (Na. 362), TDT (Na. 366), DPO (Na. 353\) |
| **2024** | LLM MoE Loops STS | DeepSeek-V2/V3 (MLA, Aux-Free MoE, MTP); Mamba-2; xLSTM; GDN; MMDiT; Moshi | Kache ya KV ya daraja la chini ya MLA; usawazishaji kwa upendeleo ![](images/image374.png); kanuni ya delta ![](images/image20.png); Full-Duplex ms 160 (Mimi) | DeepSeek (Na. 371, 372), Mamba-2 (Na. 379), GDN (Na. 382), HunyuanVideo (Na. 394), Moshi (Na. 400\) |
| **2025** | LLM Loops Diffusion Video | DeepSeek-R1 & V3.2 (DSA) & mHC; Kimi K2 (MuonClip) & KDA; Huginn/Ouro/PLT; LLaDA/Mercury; Wan 2.2 | GRPO inayothibitishwa; mwelekeo wa Sinkhorn kwenye politopu ya Birkhoff; mizunguko iliyofichika; dLLM; video ya MoE | R1 (Na. 406), V3.2 (Na. 408), mHC (Na. 409), K2 (Na. 411), Huginn (Na. 417), Ouro (Na. 418), LLaDA (Na. 424\) |
| **2026** | LLM Hybrids Video STS | DeepSeek V4 Pro; Kimi K3 (AttnRes); Gemma 4; Qwen 3.8; Nemotron 3/3.5; Mamba-3; FA-4; LTX-2.5; PersonaPlex | CSA+HCA (10% KV); umakini juu ya kina; ![](images/image320.png) \+ ![](images/image67.png)\-RoPE; mseto wa 3:1 GDN; MIMO SSM changamano; DiT ya sauti-video | K3 (Na. 443\)4, Gemma 4 156, Qwen 3.8 30, Mamba-3 32, LTX-2.5 297 |
| **2027** | LLM Diffusion Optimization | Scale-wise VAR \= dLLM; Uchambuzi wa awamu wa KV ya DeepSeek-V4; BF16 FA-bwd halisi; Hourglass LM; SafeBridge | Ulinganifu wa VAR na mtawanyiko uliofunikwa; sheria ya uhifadhi wa mwinuko wa softmax; usalama katika mizunguko | Kumar et al. (WACV'27, Na. 444\)17, OpenReview ICLR'27 15 |

Mabadiliko mawili makuu ya kimfumo katika miundo huria ya lugha ya 2024–2026 yapo katika ngazi ya usimamizi wa kumbukumbu ya GPU: ubanaji mkubwa wa hali ya muktadha (kupitia kache ya daraja la chini ya MLA na kubadilisha 75% ya safu za umakini kwa kumbukumbu thabiti ya matriki isiyotegemea urefu ya Gated DeltaNet au KDA) na mpito kwenda uwashaji mchache sana wa uzito, ambapo, kati ya jumla ya uwezo wa maarifa wa vigezo trilioni 0.7–2.8, ni 3.1–10.0% tu ya mtandao inayowashwa kwa kila tokeni4.  
![](images/image375.png)  
Kulinganisha kiasi cha kumbukumbu kilichotolewa kunaeleza uchumi wa kiutendaji wa ubashiri wa kiwakala wa muktadha mrefu: katika modeli zenye umakini kamili sawa, ukuaji wa mstari wa kache ya KV huzidi haraka ukubwa wa uzito wa modeli yenyewe, ukilazimisha ubashiri kusambazwa katika nodi kadhaa ili tu kuhifadhi historia ya mazungumzo196. Kinyume chake, muundo mseto wa 3:1 hugandisha kabisa ukuaji wa kumbukumbu katika 75% ya safu za mtandao (ukiiweka sawa na MiB 72 katika BF16 bila kujali iwapo urefu wa muktadha ni tokeni 32K au 1M), na ukiunganishwa na 3–5% ya wataalamu hai unawezesha kutoa huduma kwa njia za hatua nyingi kwa gharama ndogo mara kumi kwa ubora sawa30.

### **Jedwali A.2. Vipimo vya kimuundo na vipimo linganishi vya LLMs huria kinara na mseto (2024–2026)**

*Maelezo kuhusu vyanzo (kufikia 25.11.2026):* Vipimo vinatolewa kulingana na ripoti rasmi za kiufundi na kadi za modeli za watengenezaji; pale ambapo vipimo huru au mapitio yanapatikana (Epoch AI, Artificial Analysis, muhtasari wa kiufundi), chanzo kinaonyeshwa wazi katika kisanduku31. Kistari (—) kinamaanisha kuwa hakuna chapisho linganishi la kipimo hicho katika chanzo cha msingi.

| Modeli (Toleo, Leseni) | Uzito Jumla / Hai | Muundo wa umakini / SSM na wataalamu | Dirisha la muktadha | MMLU-Pro (%) | GPQA Diamond (%) | AIME 24 / 25 / 26 (%) | LiveCodeBench (%) | SWE-bench Verified (%) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeepSeek-V3 / 0324** (Des. 2024, MIT)29 | 671B / 37B (5.5%) | Safu 61: MLA \+ Aux-Loss-Free MoE (8/256 \+ 1 pamoja) \+ MTP | 128K | 75.9 (81.2 katika 0324\) | 59.1 (68.4 katika 0324\) | 39.2 ('24; 59.4 katika 0324\) | 46.9 (v6, 0324\) | 38.8 (Agentic, 0324\) |
| **DeepSeek-R1 / 0528** (Jan./Mei 2025, MIT)268 | 671B / 37B (5.5%) | Msingi V3 \+ RL ya hatua nyingi inayothibitishwa (GRPO) | 128K | 84.0 | 71.5 (81.0 katika 0528\) | 79.8 ('24) / 70\.0$\rightarrow$87.5 ('25) | 63\.5$\rightarrow$73.3 (v6) | 49.2 |
| **Llama 4 Maverick** (Apr. 2025, Llama 4\)280 | 400B / 17B (4.3%) | Safu nzito na za MoE zinazopishana (1/128 \+ 1 pamoja), muunganiko wa mapema | 1M (10M kwa Scout) | — | 67.0 (Epoch AI) | — | — | — |
| **Qwen3-235B-A22B** (Mei/Jul. 2025, Apache 2.0)247 | 235B / 22B (9.4%) | Safu 94: GQA (64Q / 4KV) \+ MoE (8/128), hali ya Think/Non-Think | 128K–262K (1M DCA) | 77.3 (non-think) | 62.9 (non-think) | 85.7 ('24) / 81.5 ('25, think) | 70.7 (v5, think) | 34.4 (non-think) |
| **Kimi K2 Instruct** (Jul. 2025, Mod. MIT)66 | 1.04T / 32.6B (3.1%) | Safu 61: MLA (vichwa 64) \+ MoE (8/384 \+ 1 pamoja), iliyofunzwa kwa MuonClip | 128K | 81.1 | 75.1 | 69.6 ('24) / 49.5 ('25) | 53.7 (v6, non-think) | 65.8 (71.6 multi) |
| **GLM-4.5** (Jul. 2025, MIT)282 | 355B / 32B (9.0%) | Deep MoE \+ GQA \+ MTP, mseto wa Thinking / Non-Thinking | 128K | 84.6 | 79.1 | 91.0 (AIME'24) | 72.9 | 64.2 |
| **DeepSeek-V3.2** (Des. 2025, MIT)10 | 671B / 37B (5.5%) | MLA \+ **DeepSeek Sparse Attention (DSA)** \+ GRPO ya kiwakala iliyounganishwa | 128K | \~85.0 | 82.4 | 94.17 (AIME'26) | — | 70.2 (Lugha nyingi) |
| **Nemotron 3 Nano** (Des. 2025, OpenMDW)184 | 31.6B / 3.2B (10.1%) | Mseto wa Mamba-2 \+ GQA \+ MoE nyembamba (6/128), NVFP4 | 1M (RULER 86.3) | 78.3 | 73.0 (75.0 zana) | 89.1 ('25) / 99.2 (zana) | 68.3 (v6) | 38.8 (OpenHands) |
| **GLM-5 / GLM-5.1** (Feb./Apr. 2026, MIT)321 | 744B / 40B (5.4%) | Safu 80: MLA \+ **DSA** \+ wataalamu 256 \+ Muon \+ async RL APRIL | 200K–1M | — | — | 95.4 / 95.3 (AIME'26) | — | 77.8 |
| **Qwen3.5-397B-A17B** (masika 2026, Apache 2.0)353 | 397B / 17B (4.3%) | Mseto wa 3:1 (75% **Gated DeltaNet** \+ 25% GQA) \+ Sparse MoE | 256K | — | 88.4 (muhtasari) | 91.3 (AIME'26) | 83.6 (v6) | — |
| **Gemma 4 31B Dense** (Apr./Jul. 2026, Apache 2.0)324 | 30.7B / 30.7B (100%) | Safu 60: 5:1 SWA/Global, ![](images/image320.png) **\+ ![](images/image67.png)\-RoPE** (okoa 37.5% KV), MTP | 256K | 85.2 | 84.3 (75.8 min Epoch) | 89.2 (AIME'26) | 80.0 (v6) | — |
| **Gemma 4 26B-A4B** (Apr./Jul. 2026, Apache 2.0)324 | 25.2B / 3.8B (15.1%) | Safu 30: 5:1 SWA/Global (![](images/image320.png), ![](images/image67.png)\-RoPE) \+ MoE (8/128 \+ 1 pamoja) | 256K | 82.6 | 82.3 | 88.3 (AIME'26) | 77.1 (v6) | — |
| **Nemotron 3 Ultra** (Jun. 2026, OpenMDW)326 | 550B / 55B (10.0%) | Safu 108: Mamba-2 \+ GQA (64Q/2KV) \+ **LatentMoE** (22/512) \+ 2 MTP | 1M | — | — (AA Index 56.4) | — | — | — |
| **Kimi K3** (Jul. 2026, Les. Kimi K3)4 | 2.8T / 104B (3.7%) | Mseto wa 3:1 (**KDA** \+ Gated MLA NoPE) \+ **AttnRes** \+ Stable LatentMoE (16/896) | 1M | — | — | — | — | 81.2 (FrontierSWE) |
| **DeepSeek V4 Pro** (Ago. 2026, MIT)31 | 1.6T / \~49B (3.1%) | Mseto wa **CSA \+ HCA** (27% FLOPs na 10% KV dhidi ya V3.2 katika 1M) \+ Muon (\>32T tok.) | 1M | — | \>90.0 (mapitio ya toleo) | — | 93–94 (mapitio ya toleo) | 62.7 (DeepSWE) |
| **Qwen3.8-27B** (Ago. 2026, Apache 2.0)30 | 27B / 27B (100%, VLM) | Safu 64: **48 Gated DeltaNet** (48V/16QK) \+ **16 Gated Attn** (24Q/4KV) \+ MTP | 262K (1M YaRN) | — | — (AA v4.3.2: 33.7) | — | — | 42.2 (DeepSWE 1.1) |
| **Tencent Hy4** (Ago. 2026, Huria)1 | 770B / 49B (6.4%) | Safu 78: Gated MLA \+ **DSA (IndexCache)** \+ **iHC** ya njia 4 \+ MoE (8/256 \+ 1\) | — | — | — | — | — | — |
| **Nemotron 3.5 Super** (Okt. 2026, OpenMDW)327 | 120B / 12B (10.0%) | Mseto wa Mamba-2 \+ GQA \+ LatentMoE (wataalamu 512) \+ mchoraji wa kujirudia MTP | 1M | — | — | — | — | 86\.9$\rightarrow$92.1 (Pro V2 \+ RL) |

Mienendo ya msongamano wa akili kati ya vizazi vya 2025 na 2026 inadhihirika hasa wakati wa kulinganisha kazi ngumu za kisayansi na za olimpiki (GPQA Diamond na AIME 2026\) na ufanisi wa vigezo wa modeli zenye kina cha kujirudia10.  
![](images/image376.png)  
Data iliyotolewa inafichua kanuni muhimu: katika kazi za ubashiri wa kimantiki wa mfululizo (AIME, MATH-500), kipengele cha uamuzi si idadi ghafi ya vigezo vya kipekee bali *kina halisi cha mageuzi ya mfululizo yasiyo ya mstari*, kinachofikiwa ama waziwazi kupitia hali ya kufikiri ndani ya muktadha (hali ya Thinking katika Gemma 4 26B-A4B yenye vigezo hai 3.8B hupandisha AIME 2026 hadi 88.3%, dhidi ya 20.8% kwa Gemma 3 27B isiyofikiri) au kwa siri ndani ya hali iliyofichika kupitia mikondo ![](images/image317.png) ya kujirudia juu ya rundo la pamoja la safu katika Ouro-2.6B286.

### **Jedwali A.3. Modeli za lugha zenye kina cha kujirudia (mizunguko) na za mtawanyiko (2025–2026)**

| Modeli / Muundo | Mfumo na topolojia ya kina | Vigezo vya kipekee / Tokeni za mafunzo | Vipimo vikuu vya kijaribio na ongezeko la kasi |
| :---- | :---- | :---- | :---- |
| **Huginn-0125** (arXiv:2502.05171)3 | Mzunguko wa sandwichi ![](images/image313.png) wenye uingizaji wa muunganiko wa pembejeo ![](images/image315.png) na ![](images/image314.png), ![](images/image316.png) (![](images/image377.png)) | 3.5B / tokeni 800B (4,096 MI250X) | Kadri idadi ya mizunguko inavyokua ![](images/image378.png): ARC-Easy 49.07%![](images/image275.png)69.91%, HellaSwag 43.46%![](images/image275.png)65.21%, GSM8K CoT ![](images/image275.png)42.08%; ushiriki wa KV wa *zero-shot* katika nafasi 4 bila hasara kwenye MT-Bench (5.86)284 |
| **Ouro-1.4B & Ouro-2.6B** (arXiv:2510.25741)286 | Mzunguko wa rundo kamili (![](images/image317.png)) wenye lango linalojifunzwa la utokaji mapema (lango la ACT) | 1.4B na 2.6B / tokeni 7.7T | **Ouro-1.4B**: MMLU 67.3%, GSM8K 78.9%, MATH-500 82.4%; **Ouro-2.6B**: MMLU 74.6%, MMLU-Pro 55.7%, BBH 80.5%, MATH-500 **90.8%** (inalingana na modeli nzito hadi 12B)286 |
| **PLT & LoopCoder-v2 7B** (arXiv:2510.24824, 2606.18023)33 | Bomba la Cross-Loop Parallelism (CLP) \+ KV ya pamoja ya mzunguko wa kwanza \+ Gated SWA (![](images/image379.png)) | 1.7B hai / 7B nzito (tokeni 18T za msimbo na maandishi) | Huondoa adhabu ya ucheleweshaji wa mfululizo (+96%![](images/image275.png)\~4% mzigo wa ziada katika ![](images/image380.png)); \+5.0 pp usahihi katika mizunguko 2, ukomo umebainishwa katika ![](images/image381.png) kutokana na msogeo wa awamu wa CLP33 |
| **Inkling 2 Mini** (Thinking Machines, Nov. 2026\)197 | Sandwichi ya matumizi ![](images/image382.png) ya safu 24 \+ AttnRes \+ MoE (8/128) | 26.4B jumla / 3.4B za kipekee hai (vichocheo 5.4B) | Muktadha wa tokeni 1,048,576, Apache 2.0, SWA 5 za ndani (1024) \+ GQA 1 ya kimataifa kwa kizuizi, kache ya KV KiB 192/tokeni197 |
| **LLaDA-8B / LLaDA-MoE** (arXiv:2502.09992)35 | Transfoma ya mtawanyiko uliofunikwa ya pande mbili (MDM, hasara ya ELBO yenye uzito ![](images/image318.png)) | 8B nzito; 7B-A1B MoE | Usawa na LLaMA-3 8B kwa FLOPs sawa; Instruct (ufunguaji wa vizuizi): GSM8K **78.6%**, MATH **42.2%**, CMMLU 69.9%; inashinda laana ya kugeuza (*reversal curse*)57 |
| **Dream 7B** (arXiv:2508.15487)57 | LLM ya mtawanyiko kipande-kipande iliyoanzishwa kutoka uzito unaojirejelea | 7B nzito | MATH **51.2%**, HumanEval **54.3%**, upangaji imara na ujazaji wa pande mbili57 |
| **Mercury Coder Mini / Small** (arXiv:2506.17298)58 | LLM ya kibiashara ya mtawanyiko wa msimbo yenye uzalishaji sambamba wa tokeni | Ukubwa uliofungwa (matrilioni ya tokeni) | Kasi ya uchakataji kwenye NVIDIA H100 ya kawaida: **tok 1,109/s** (Mini) na **tok 737/s** (Small) kwa kipimo cha Artificial Analysis (hadi mara 10 haraka kuliko modeli za AR)58 |
| **LoopMDM & Looped UDLM** (arXiv:2605.26106, 2610.30066)56 | Mzunguko wa uchaguzi juu ya safu za awali-kati ndani ya kiondoa-kelele cha mtawanyiko kipande-kipande | 125M–170M (NeurIPS 2026\) | Hufikia NLL ileile ya uthibitishaji kwa **FLOPs chache mara 3.34 za mafunzo** kwenye FineWeb-Edu; \+8.5 pp kwenye GSM8K; utokaji unaobadilika huokoa hadi 34.8% ya mizunguko56 |

### **Jedwali A.4. Visimbaji vya maono na modeli zalishi za picha na video (2012–2026)**

| Modeli (Mwaka) | Aina na utaratibu mkuu | Ukubwa / Ubanaji uliofichika | Vipimo vilivyothibitishwa vya ubora na kasi |
| :---- | :---- | :---- | :---- |
| **AlexNet** (2012) ![](images/image275.png) **ResNet-152** (2015) ![](images/image275.png) **ViT-H/14** (2020)167 | Mageuzi kutoka 2D CNNs (ReLU+Dropout) hadi mitandao ya baki na transfoma za vipande | 60M ![](images/image275.png) 60M ![](images/image275.png) 632M | Usahihi wa ImageNet-1K Top-1: **63.3%** (AlexNet) ![](images/image275.png) **78.3%** (ResNet-152, mkusanyiko 3.57% kosa la Top-5) ![](images/image275.png) **88.55%** (ViT-H/14 JFT)177 |
| **SigLIP 2** (Feb. 2025, arXiv:2502.14786)300 | ViT ya lugha nyingi (lugha 109): Hasara ya Sigmoid \+ kisimbuzi LocCa \+ SILC/TIPS \+ NaFlex | 86M (B), 303M (L), 400M (So400m), 1B (g) | ImageNet-1K zero-shot Top-1: **84.3%** (So400m/16 @ 512px) na **85.0%** (ViT-g/16 @ 384px); COCO T2I R@1: 53.2% kwa B/16 300 |
| **V-JEPA 2** (Jun. 2025, arXiv:2506.09985)59 | Ubashiri unaojisimamia wa sifa za video bila pikseli wala maandishi \+ V-JEPA 2-AC | Imefunzwa kwenye VideoMix22M (hadi fremu 64 za 384×384) | Something-Something v2: **77.3%** Top-1; PerceptionTest: **84.0%**; utabiri wa vitendo Epic-Kitchens-100: **39.7 R@5** (+44% rel.)59 |
| **DINOv3** (Ago. 2025, arXiv:2508.10104)301 | Unyonyaji-binafsi kwenye picha 1.7B \+ **Gram Anchoring** ya ramani nzito za vipande | Kutoka 21.6M (ViT-S/16) hadi **7B** (ViT-7B/16) | Uchunguzi wa mstari wa sifa zilizogandishwa: ImageNet-1K **88.0%**, ugawaji wa ADE20k **55.9 mIoU** (dhidi ya 49.5 kwa DINOv2-g/14)301 |
| **ADM** ![](images/image275.png) **LDM-4** ![](images/image275.png) **DiT-XL/2** ![](images/image275.png) **SiT-XL/2 \+ REPA** ![](images/image275.png) **DDT-XL/2**36 | Mageuzi ya uzalishaji wa ImageNet 256×256: U-Net ya pikseli ![](images/image275.png) U-Net ya VAE ![](images/image275.png) DiT ![](images/image275.png) upatanisho na DINOv2 ![](images/image275.png) DiT iliyotenganishwa | 554M / 400M / 675M / 675M / 675M | FID-50K kwenye ImageNet 256×256 (kwa CFG, chini ni bora): **4.59** (ADM) ![](images/image275.png) **3.60** (LDM-4) ![](images/image275.png) **2.27** (DiT-XL/2) ![](images/image275.png) **2.06** (SiT-XL/2) ![](images/image275.png) **1.42** (+REPA, mlingano haraka mara 17.5) ![](images/image275.png) **1.26** (DDT-XL/2, 2025–2026)36 |
| **FLUX.1** (2024) ![](images/image275.png) **FLUX.2** (Nov. 2025, BFL)174 | Latent Rectified Flow \+ MMDiT; katika toleo la 2 VLM Mistral-3 24B \+ VAE ya chaneli 128 | 12B (FLUX.1) ![](images/image275.png) 32B (FLUX.2 \[dev\]) | Uzalishaji uliounganishwa na uhariri wa picha nyingi hadi MP 4 kwa idadi inayodhibitiwa ya hatua na uandishi sahihi wa herufi299 |
| **HunyuanVideo** (Des. 2024\) & **1.5** (Nov. 2025\)257 | Dual-to-Single Stream DiT \+ kisimbaji maandishi MLLM \+ Causal 3D-VAE \+ 3D-RoPE | 13B (v1.0, ubanaji 4×8×8) / **8.3B** (v1.5) | v1.0: 66.5% ubora wa mwendo katika jaribio la upofu (60–80 GB VRAM); v1.5: uundaji kwa **~s 75 kwenye RTX 4090 moja** (hatua zilizonyonywa)297 |
| **Wan 2.1** (Feb. 2025\) & **Wan 2.2** (Jul. 2025, Apache 2.0)172 | Flow-Matching DiT; katika 2.2, **MoE ya muda yenye wataalamu 2 kwa SNR** na VAE iliyobanwa | **27B-A14B MoE** (4×8×8) na **TI2V-5B** (4×16×16) | Kiongozi kati ya modeli huria katika urembo (85.3 kwenye Wan-Bench 2.0) na VBVR (0.371 dhidi ya 0.273 kwa CogVideoX-1.5); modeli ya 5B huunda 720p@24fps kwenye RTX 4090 moja172 |
| **LTX-Video** ![](images/image275.png) **LTX-2** ![](images/image275.png) **LTX-2.5** (Ago. 2026, Lightricks)259 | Video-VAE iliyobanwa sana (1:192) ![](images/image275.png) **DiT ya sauti-video ya mikondo miwili isiyo linganifu** yenye umakini mtambuka wa 1D/3D-RoPE | 2B/13B ![](images/image275.png) 19B (14B V \+ 5B A) ![](images/image275.png) **22B** (+Gemma 4 12B) | Uzalishaji wa pamoja wa video hadi 4K (hadi s 20 katika Fast) na sauti ya stereo ya 24 kHz (mazungumzo, athari za sauti, usawazishaji midomo) katika mkondo mmoja; huendeshwa kuanzia GB 12–24 VRAM katika FP8 297 |

Kufikia 2026, katika nyanja za maono na usemi kwa wakati mmoja, modeli zalishi zilikuwa zimekaribia mipaka miwili ya msingi ya kimaumbile: kikomo cha usahihi wa ujenzi upya wa kisimbaji-kisimbuzi kilichofichika chenyewe (rFID \= 1.20 kwa SD-VAE ya kawaida kwenye ImageNet 256×256) na muda wa wastani wa mapumziko ya asili kati ya zamu katika mazungumzo ya moja kwa moja ya binadamu (ms 230 kulingana na vipimo vya lugha mbalimbali)70.  
![](images/image383.png)  
Kwamba viondoa-kelele vilifikia kizingiti cha FID cha 1.26 dhidi ya 1.20 cha SD-VAE yenyewe kunaeleza kwa nini mwelekeo wa utafiti katika nusu ya pili ya 2025–2026 ulihama kutoka kurekebisha transfoma ya mtawanyiko yenyewe hadi kubuni upya nafasi zilizofichika za visimbaji-visimbuzi, kuanzia urekebishaji wa mwisho-hadi-mwisho wa VAE kwa REPA-E hadi nafasi ya chaneli 128 ya **FLUX.2-VAE** na nafasi ya video iliyobanwa sana ya **Wan2.2-VAE**36. Kwa upande wake, katika safu ya usemi, mpito kwenda kiwango cha chini sana cha fremu cha **12.5 Hz** (hatua ya ms 80 katika Mimi, Qwen3-Omni na Qwen3-TTS) uliwezesha kutosheleza uzalishaji wa pakiti ya kwanza ya sauti katika hatua moja au mbili za kisimbuzi kinachojirejelea, na kufanya mawasiliano ya moja kwa moja ya sauti yenye ukatizaji kutotofautishika kimuda na mazungumzo kati ya watu48.

### **Jedwali A.5. Muhtasari wa sifa na vipimo vya safu ya usemi: STT (ASR), TTS na Full-Duplex STS (2020–2026)**

| Mfumo (Mtengenezaji, Mwaka) | Darasa na muundo | Kiwango cha tokeni / Kodeki | Vipimo vilivyothibitishwa vya usahihi, kasi na ucheleweshaji |
| :---- | :---- | :---- | :---- |
| **Conformer** (Google, 2020\)203 | Mseto wa STT Macaron FFN \+ MHSA \+ DepthwiseConv \+ RNN-T | 25 Hz (upunguzaji 4×) | LibriSpeech test-clean / test-other WER: **2.1% / 4.3%** (bila LM), **1.9% / 3.9%** (na LM); toleo la 10M: 2.7% / 6.3%203 |
| **Whisper Large-v3** (OpenAI, 2022–2023)229 | STT 1.55B Encoder-Decoder Transformer (safu 32+32, mel 128-bin) | Kisimbaji 50 Hz (dirisha la s 30) | LibriSpeech test-clean **1.86–2.01% WER**, test-other **4.2–5.0% WER**; wastani wa FLEURS kwa lugha 99 ~10.6% WER; kasi ~145.5 RTFx229 |
| **SenseVoice-Small** (Alibaba, 2024\)263 | Kisimbaji cha STT ASR kisichojirejelea \+ hisia (SER) \+ matukio | NAR mwisho-hadi-mwisho | Zaidi ya **mara 15 haraka** kuliko Whisper-Large na **mara 5 haraka** kuliko Whisper-Small, na utambuzi wa hisia na matukio ya sauti263 |
| **Parakeet-TDT-0.6B-v3 & Canary-1B-v2** (NVIDIA, Sep. 2025\)193 | STT FastConformer (hatua 8×) \+ **TDT** (kuruka fremu 0–4) / AED | **12.5 Hz** (fremu ya ms 80) | **Parakeet-TDT-0.6B-v3**: wastani wa 6.32% WER kwa kasi ya **3,332.7 RTFx** (mara 54 haraka kuliko LLM-ASR); **Canary-1B-v2**: lugha 25, 7.15% EN WER, 749 RTFx229 |
| **Voxtral / Voxtral Realtime** (Mistral, 2025–2026)316 | STT LLM asilia ya sauti (3B/24B, muktadha 32K \= dak 40 \+ wito wa chaguo-msingi) | Usimbaji wa mtiririko | Apache 2.0; **Voxtral Realtime** kwa ucheleweshaji wa **ms 480** inalingana na Whisper ya nje ya mtandao, na katika ms 960 inazidi misingi316 |
| **GigaAM-v3 & Multilingual** (Sber, 2025–2026)317 | STT Conformer SSL (mtindo wa HuBERT kwenye saa 2M kwa usawazishaji wa grafu) | 25 Hz (hatua ya ms 40) | Inazidi Whisper Large-v3 na Omnilingual-1B kwenye korpasi za Asia ya Kati zisizowakilishwa vyema na simu za papo hapo317 |
| **Nemotron 3.5 Transcribe** (NVIDIA, Okt. 2026\)348 | Kisimbaji cha wataalamu sambamba cha STT (0.6B TDT \+ Sortformer iliyogandishwa) \+ LLM | Vipande vya s 30 (fremu 375, 12.5 Hz) | Unukuzi wa neno-kwa-neno na uliopangwa kwa wakati mmoja, alama za muda za maneno na utenganishaji wa wasemaji wa mwisho-hadi-mwisho juu ya tokeni 65K (BF16/FP8/NVFP4)348 |
| **CosyVoice 3** (Alibaba, Mei 2025\)46 | TTS AR-LLM ya tokeni za usemi \+ kizalishaji cha Flow-Matching \+ DiffRO RL | **25 Hz** mkondo mmoja **FSQ** (MinMo) | Kiongozi kwenye kipimo rejea cha CV3-Eval "in-the-wild", *bi-streaming* ya pande mbili na uigaji sauti mtambuka wa lugha46 |
| **Qwen3-TTS** (Alibaba, Jan. 2026\)341 | TTS LLM ya njia mbili (0.6B/1.7B, saa 5M) \+ **MTP** ya vitabu 16 vya misimbo | **12.5 Hz** (16 RVQ) au **25 Hz** (DiT) | Pakiti ya kwanza ya sauti katika **~ms 97–100** kwenye njia ya kisababishi ya 12.5 Hz; upunguzaji wa makosa wa 66% kwa ZH$\rightarrow$KO dhidi ya CosyVoice 3 (4.82 dhidi ya 14.4 WER); \>dak 10 za usemi thabiti63 |
| **Kyutai Pocket TTS** (Jan. 2026, MIT)315 | TTS LM endelevu ya sauti yenye kelele iliyofichika (vigezo 100M) | Pato la 24 kHz bila GPU | Huendeshwa **~mara 6 haraka kuliko muda halisi kwenye viini 2 vya CPU** (MacBook Air M4), ucheleweshaji wa kipande cha kwanza ~ms 200, uigaji sauti, lugha 6 344 |
| **Fish Audio S2-Pro** (Mac. 2026\)158 | TTS Dual-AR ya mfululizo (Fast AR juu ya vitabu vya misimbo) \+ GRPO \+ SGLang | RVQ ya vitabu 10 vya misimbo (msingi DAC) | Lugha 80+, **TTFA ~ms 100**, **RTF 0.195** kwenye H200 (\>tok 3000/s), ushindi wa 81.88% kwenye EmergentTTS-Eval (91.61% katika paralinguistics)55 |
| **Moshi \+ Mimi** (Kyutai, Okt. 2024\)26 | STS Full-duplex RQ-Transformer (7B Helium \+ Depth Tr.) \+ Inner Monologue | **Mimi: 12.5 Hz**, 8 RVQ, **1.1 kbit/s** | Full-Duplex STS ya kwanza huria: ucheleweshaji wa **ms 160** kinadharia / **ms 200** kiutendaji; TTS ya mtiririko WER 4.7%, ASR WER 5.7%26 |
| **Qwen3-Omni & 3.5-Omni** (Alibaba, 2025–2026)303 | STS ya aina zote **Thinker–Talker MoE** \+ kisimbaji **AuT** \+ Code2Wav ya kisababishi | **12.5 Hz** RVQ \+ MTP (ARIA katika 3.5) | Ucheleweshaji wa mazungumzo ya sauti **ms 234** (ms 547 sauti+video), SOTA huria kwenye vipimo 32 kati ya 36 vya sauti bila kushuka kwa MMLU ya maandishi (81.69%)304 |
| **NVIDIA PersonaPlex 7B** (Jan. 2026\)68 | STS Full-Duplex (msingi Moshi \+ Mimi) yenye maelekezo mseto yaliyobandikwa (maandishi+sauti) | **12.5 Hz** Mimi (dirisha la fremu 2,048) | Full-Duplex-Bench uhalisia DMOS **3.90 ± 0.15** (dhidi ya 3.72 kwa Gemini na 3.11 kwa Moshi), mfanano wa sauti iliyoigwa SSIM **0.57**68 |
| **NemotronLabs VoiceChat** (NVIDIA, Sep. 2026\)69 | Kisimbuzi cha STS Full-Duplex \+ kisimbaji cha mtiririko \+ tawi saidizi la RNN-T \+ **Tool Calling** | Pato sambamba la mtiririko | Full-Duplex-Bench 1.0: **100% ushughulikiaji ukatizaji**, ubora wa jibu 4.33/5; FDB 1.5: **93% kurudi kwenye usemi** baada ya viitikio; FDB 3.0: **82.5% F1 ya uchaguzi wa zana**69 |

### **Jedwali A.6. Sajili ya hazina kuu huria za miundo ya mitandao ya neva na viini (Mfumo Ikolojia Huria)**

| Kikoa | Hazina (GitHub / Shirika) | Leseni | Mifumo iliyotekelezwa na thamani ya kihandisi |
| :---- | :---- | :---- | :---- |
| **Katalogi ya miundo ya LLM** | rasbt/llm-architecture-gallery197 | Apache-2.0 | Metadata ya models.yml, michoro na kikokotoo cha kumbukumbu kwa miundo 132 ya kisasa ya LLM (imesasishwa Novemba 2026\) |
| **Viini vya umakini (Hopper / Blackwell)** | Dao-AILab/flash-attention223 | BSD-3 | FlashAttention-1/2/3 na **FlashAttention-4** katika Python CuTe-DSL (online softmax yenye masharti, mabomba yasiyo ya pamoja ya B200) |
| **Umakini uliofichika na mchache \+ MoE** | deepseek-ai/DeepSeek-V3, DeepSeek-V3.2-Exp, FlashMLA, DeepEP, DeepGEMM50 | MIT | Utekelezaji rejea wa MLA, DeepSeek Sparse Attention (DSA), FP8 GEMM na uelekezaji wa wataalamu baina ya seva |
| **Miunganisho ya juu kwenye uso wa Birkhoff** | tokenbender/mHC-manifold-constrained-hyper-connections384 | MIT | Utekelezaji wa utafiti wa DeepSeek **mHC** (arXiv:2512.24880) wenye mwelekeo wa Sinkhorn–Knopp |
| **Umakini wa mstari na mitandao ya delta** | fla-org/flash-linear-attention9 | MIT | Viini vya kasi kubwa vya Triton / TileLang kwa **Gated DeltaNet**, **GDN-2**, **Kimi Delta Attention (KDA)**, GLA, RetNet, RWKV-7 na **AttnRes** |
| **Modeli za nafasi ya hali (SSM)** | state-spaces/mamba (s4)207 | Apache-2.0 | Vichanganuzi rasmi vya CUDA na vizuizi vya **S4**, **S4D**, **Mamba-1**, **Mamba-2 (SSD)** na **Mamba-3 (MIMO \+ Complex RoPE)** |
| **LSTM ya matriki na RNNs za kimienendo** | NX-AI/xlstm, mlstm\_kernels; BlinkDL/RWKV-LM175 | Apache-2.0 | Viini vya Triton/CUDA kwa **mLSTM / xLSTM 7B** na mageuzi ya kimienendo ya hali ya **RWKV-5/6/7 ("Goose")** |
| **Kina cha kujirudia na LMs zenye mizunguko** | seal-rg/recurrent-pretraining (Huginn); rkstgr/LoopLM (Ouro)42 | Apache-2.0 | Mafunzo ya awali yenye kina cha kujirudia ya **Huginn-0125** na utokaji unaobadilika katika modeli zenye mizunguko za **Ouro** |
| **Mafunzo ya uzito wa haraka wakati wa ubashiri** | a1600012888/LaCT; nikhilvyas/SOAP192 | MIT | Mafunzo ya wakati wa majaribio ya vipande vikubwa **LaCT** katika PyTorch safi na kirekebisha-hali cha daraja la pili **SOAP** |
| **LLMs za mtawanyiko na visimbaji vya kisasa** | ML-GSAI/LLaDA; AnswerDotAI/ModernBERT; google-research/big\_vision186 | MIT / Apache-2.0 | Mtawanyiko wa maandishi uliofunikwa **LLaDA-8B / MoE**, kisimbaji cha muktadha mrefu **ModernBERT** na **SigLIP 2** |
| **Uzalishaji wa picha na sauti-video wa DiT** | CompVis/latent-diffusion, black-forest-labs/flux, Wan-Video/Wan2.2, Tencent-Hunyuan/HunyuanVideo-1.5, Lightricks/LTX-2 296 | Apache-2.0 / Comm. | Safu nzima kutoka LDM ya kwanza hadi kizalishaji cha video cha MoE **Wan 2.2** na sauti-video ya pamoja **LTX-2 / LTX-2.5** |
| **Safu ya usemi na njia mbili kamili** | kyutai-labs/moshi, kyutai-labs/pocket-tts, NVIDIA/personaplex, NVIDIA/NeMo, QwenLM/Qwen3-Omni, QwenLM/Qwen3-TTS, FunAudioLLM/CosyVoice, fishaudio/fish-speech, salute-developers/GigaAM26 | MIT / Apache-2.0 | Kodeki ya **Mimi**, **Moshi** na **PersonaPlex** za njia mbili kamili, visimbuzi vya **FastConformer / TDT**, modeli ya aina zote **Qwen3-Omni** na usanisi wa CPU **Pocket TTS** |

## **Kiambatisho B. Orodha za programu rejea za mifumo yote mikuu**

Hapa chini kuna moduli kumi na mbili zinazojitegemea za Python (torch) zinazotekeleza mifumo mikuu ya kihisabati ya vikoa vyote kumi vilivyoshughulikiwa katika sura za 1958–2027.

### **Orodha B.1. Perceptron (1958) na injini ya unyumbulishaji wa kiotomatiki wa hali ya nyuma (1970–1986)**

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

### **Orodha B.2. Vizuizi vya msingi vya Transformer++: RMSNorm (2019), SwiGLU (2020) na kizuizi cha Conformer (2020)**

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

### **Orodha B.3. Mageuzi ya kumbukumbu yenye malango: LSTM yenye lango la kusahau (1997–2000) dhidi ya mLSTM katika xLSTM (2024–2025)**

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

### **Orodha B.4. Viboreshaji vya matriki: Muon yenye mzunguko wa Newton–Schulz na QK-Clip (2024–2026) na SOAP (2024–2025)**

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

### **Orodha B.5. Safu ya kisasa ya umakini: p-RoPE (2021/2026), online softmax ya FlashAttention-4 (2022–2026), MLA (2024) na DSA (2025)**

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

### **Orodha B.6. Sparse Normalized LatentMoE yenye usawazishaji bila adhabu ya hasara (2024–2026)**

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

### **Orodha B.7. Mitandao ya mstari ya delta na SSMs: Gated DeltaNet / KDA (2024–2026) na Mamba-3 MIMO RoPE-SSM (2026)**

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

### **Orodha B.8. Topolojia ya kina: miunganisho ya juu mHC (2025–2026), Attention Residuals (2026) na Test-Time Training (2024–2025)**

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

### **Orodha B.9. Mitandao yenye kina cha kujirudia (mizunguko): Looped Transformer yenye ACT (2025) na bomba la PLT (2025–2026)**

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

### **Orodha B.10. Rectified Flow endelevu yenye REPA (2022–2026) na mtawanyiko kipande-kipande uliofunikwa LLaDA (2025)**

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

### **Orodha B.11. Mafunzo ya kufikiri na upatanisho bila mkosoaji: DPO (2023) na GRPO (2024–2026)**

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

### **Orodha B.12. Safu kamili ya usemi: CTC (2006), RVQ na FSQ (2021–2025), TDT (2023) na hatua ya Full-Duplex ya Moshi / PersonaPlex (2024–2026)**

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

## **Kiambatisho C. Yale ambayo `basalt` tayari inayaunga mkono kutoka kwenye monografia**

Kiambatisho hiki kinaoanisha aina za modeli na mifumo ambayo monografia inaichukulia kama hatua muhimu (zaidi 2012–2027, pamoja na misingi ambayo `basalt` inaitegemea) na tawi la `main` la `basalt` kufikia 2026-11-27. Safumlalo hupewa hadhi ya *inaungwa mkono* tu pale ambapo `model_type` iliyosajiliwa, bendera inayokubaliwa au njia iliyoelekezwa inaifikia kwa uzito halisi. Viini vinavyojitegemea, bendera zinazokataliwa au za majaribio pekee, na moduli zinazopakia uzito kwa juhudi bora juu ya kiunzi chenye mbegu huhesabiwa kama *sehemu*. Pale ambapo README ya `basalt` inapingana na msimbo au CHANGELOG, msimbo na CHANGELOG hushinda.

Viungo kwenda `https://github.com/goodmai/mlx-swift-lm/...` vinaelekeza kwenye toleo la uma lililofungwa `8e76c2f` (`Package.swift`), ambalo linashikilia tafsiri nyingi za miundo.

Orodha ya ukaguzi ya safumlalo hizi kwa kitabu cha matatizo cha monografia inafuatiliwa katika suala [#816](https://github.com/goodmai/basalt/issues/816).

### Misingi (Basis)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Perceptron Mark I kama mashine ya maunzi | 1958; B.1 | nje ya upeo | Kifaa halisi cha kimaumbile. Kitengo cha mstari chenyewe ni `MLXNN.Linear`. |
| Unyumbulishaji wa kiotomatiki wa hali ya nyuma na uenezaji nyuma | 1970–1986; B.1 | inaungwa mkono | MLX `valueAndGrad` katika wafunzaji wa adapta: [`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift), [`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift), [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) |
| Mitandao ya mkunjo (LeNet, AlexNet, VGG, Inception) | 1989–2014 | sehemu | Mikunjo inaonekana tu ndani ya visimbaji na visimbuzi: shingo ya SAM katika [`DeepSeekOCRSAM.swift`](../../Sources/BasaltInference/DeepSeekOCRSAM.swift) na [`CausalConv3d.swift`](../../Sources/BasaltInference/Video/CausalConv3d.swift). Hakuna njia ya uainishaji wa picha. |
| Miunganisho ya baki na tawi la Pre-LN (ResNet, Pre-LN ResNet, GPT-2) | 2015–2019 | inaungwa mkono | Kila kizuizi cha kisimbuzi katika uma, k.m. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) na [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) |
| LSTM na GRU | 1997, 2014; B.3 | sehemu | Ni sLSTM pekee, seli ya LSTM yenye malango ya kipeo, kama kizuizi cha hiari cha `xlstm` ([`XLSTMOps.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMOps.swift), [#864](https://github.com/goodmai/basalt/pull/864)). Ni ya bandia: haina mpangilio wa nakala ya umma na inajaribiwa tu kwenye mfano mdogo dhidi ya rejea ya CPU. Hakuna LSTM ya kawaida wala GRU. |
| Seq2Seq yenye umakini wa nyongeza (Bahdanau) | 2014 | sehemu | Ruwaza ya kisimbaji→kisimbuzi ipo tu kama kisimbaji cha sauti → LLM (Nemotron 3.5 Transcribe, [`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)) na kama umakini mtambuka wa maandishi katika viunzi vya DiT. Ukokotoaji wa alama wa nyongeza haupo. |
| Transformer yenye umakini wa vichwa vingi, na LM ya kisababishi ya kisimbuzi pekee (GPT-1…3) | 2017–2020 | inaungwa mkono | MLX SDPA iliyounganishwa katika kila modeli ya uma. Njia zilizounganishwa za Basalt zipo katika [`FusedTransformerKernels.swift`](../../Sources/BasaltInference/FusedTransformerKernels.swift). Inahudumiwa na `basalt serve` kupitia APIs za OpenAI na Anthropic ([commands](../commands.md)). |
| Kisimbaji cha pande mbili BERT na LM iliyofunikwa | 2018 | sehemu | Visimbaji vya familia ya BERT vinahudumia `/v1/embeddings` na `/v1/rerank` ([`Bert.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXEmbedders/Models/Bert.swift), [#178](https://github.com/goodmai/basalt/issues/178)). Hakuna kichwa cha MLM wala mafunzo ya MLM. |
| ModernBERT | 2024 | bado | MLXEmbedders inasafirisha Bert, NomicBert, Qwen3, Gemma3 na LFM2Bidirectional, na haina ModernBERT. |
| Sheria za upanuzi, Chinchilla, μP | 2020–2022 | nje ya upeo | Hizi zinatawala ugawaji wa ukokotoaji wa mafunzo ya awali, na basalt haifanyi mafunzo ya awali. |

### Umakini na usimbaji wa nafasi (Attention/LLM)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| MQA na GQA | 2019, 2023 | inaungwa mkono | Vichwa vya KV vya pamoja katika kila umakini wa uma. Qwen3.8-27B hutumia vichwa 4 vya KV. Safu za kimataifa za Gemma 4 12B hutumia `num_global_key_value_heads = 1`. Upimaji wa KV upo katika [models](../models.md). |
| FlashAttention: umakini wa vigae wenye online softmax | 2022; B.5 | inaungwa mkono | Metal SDPA iliyounganishwa (`MLXFast.scaledDotProductAttention`). Vipande vya *prefill* visivyounganishwa vinadhibitiwa na [`PrefillAttentionScratch.swift`](../../Sources/BasaltInference/PrefillAttentionScratch.swift) ([#762](https://github.com/goodmai/basalt/issues/762)). |
| Viini vya FlashAttention-2/3/4 | 2023–2026; B.5 | nje ya upeo | Viini vya CUDA kwa Ampere, Hopper na Blackwell (utaalamu wa *warp*, TMA, kipeo kilichoigwa na FMA). Kwenye Apple GPUs, MLX Metal SDPA inachukua nafasi hii. |
| RoPE | 2021 | inaungwa mkono | Familia zote za LLM zinazohudumiwa, k.m. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) |
| Upanuzi wa muktadha wa YaRN | 2023 | inaungwa mkono | `--rope-yarn` kwa Qwen 3.5/3.6/3.8 ([`RopeYarnStage.swift`](../../Sources/BasaltInference/RopeYarnStage.swift), [#729](https://github.com/goodmai/basalt/issues/729)) |
| ALiBi | 2021 | bado | Hakuna ushahidi uliopatikana. |
| Upendeleo wa nafasi linganishi (T5) | 2019 | sehemu | Inkling 2 inaongeza upendeleo linganishi unaojifunzwa (`d_rel` 16, `rel_extent` 1024) katika [`Inkling2Attention.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Attention.swift). Upendeleo wa makundi wa mtindo wa T5 haupo. |
| Mpishano wa ndani/kimataifa wenye madirisha yanayoteleza (ModernBERT 1:2, Gemma 4 5:1) | 2024–2026 | inaungwa mkono | Gemma 4 hutumia dirisha la tokeni 1024 kwa uwiano 5:1. Usimbuzi wa makundi hupitia [`BatchRotatingKVCache.swift`](../../Sources/BasaltInference/BatchRotatingKVCache.swift) ([#255](https://github.com/goodmai/basalt/issues/255)). |
| Mzunguko wa sehemu wa p-RoPE | 2026; B.5 | inaungwa mkono | `partial_rotary_factor` 0.25 kwenye safu za kimataifa za Gemma 4 ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift)). YaRN inakataliwa kwenye p-RoPE ([#729](https://github.com/goodmai/basalt/issues/729)). |
| Funguo zinazotumika upya kama thamani, K = V (Gemma 4) | 2026 | inaungwa mkono | Uma unasoma `attention_k_eq_v`. `--experimental-kv-shared-row` huhifadhi safumlalo moja ya thamani 640 kwa kila kichwa, 0.625× ya KV ya kimataifa ([`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), [#645](https://github.com/goodmai/basalt/issues/645)). |
| Safu za NoPE (safu za kimataifa za Kimi K3) | 2026 | inaungwa mkono | `no_rope_layer_indices` katika Flint ([`FlintConfiguration.swift`](../../Sources/BasaltInference/Models/Flint/FlintConfiguration.swift)). Ripple-65B hutumia NoPE pamoja na RoPE ya sehemu ([#520](https://github.com/goodmai/basalt/issues/520)). |
| Pato la umakini lenye lango (Qwen 3.8 Gated Attention) | 2026 | inaungwa mkono | `sigmoidMultiply(merged, gate)` katika [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift), ikiongozwa na usanidi `attn_output_gate`. |
| MLA, umakini uliofichika wa vichwa vingi | 2024; B.5 | inaungwa mkono | deepseek_v2/v3 ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)) huhifadhi kache ikiwa imefunguliwa kwa kila kichwa ([models](../models.md)). bailing_hybrid huhifadhi kache iliyofichika iliyomezwa ([`BailingHybridMLAAbsorption.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridMLAAbsorption.swift), [#672](https://github.com/goodmai/basalt/issues/672)). |
| Gated MLA (Kimi K3, Tencent Hy4) | 2026 | sehemu | `GatedMLAAttention` yenye malango ya pato na thamani na NoPE ([`GatedMLAAttention.swift`](../../Sources/BasaltInference/Attention/GatedMLAAttention.swift), [#864](https://github.com/goodmai/basalt/pull/864)) inalingana na rejea ya CPU kwenye mifano midogo, lakini hakuna aina ya modeli inayoitumia. MLA ya bailing_hybrid pia inakubali chaguo za NoPE na lango la pato, bila uendeshaji wa uzito halisi bado ([#672](https://github.com/goodmai/basalt/issues/672)). Hakuna nakala ya Kimi K3 wala Tencent Hy4 iliyoendeshwa. |
| Native Sparse Attention (NSA) | 2025 | sehemu | `--attention-backend nsa` pamoja na `--nsa-window` ([`KVCacheOptions.swift`](../../Sources/BasaltCLI/KVCacheOptions.swift), [`SageMXKVCache+NSA.swift`](../../Sources/BasaltInference/Attention/SageMXKVCache+NSA.swift), [#864](https://github.com/goodmai/basalt/pull/864)) huendesha makadirio ya majaribio ya matawi matatu: ubanaji wa wastani, vizuizi top-k kupitia [`BlockSparseRoutingMetal.swift`](../../Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift) na dirisha linaloteleza, vikichanganywa kwa malango tuli badala ya yale yaliyofunzwa. Hakuna jedwali la kasi au *perplexity* la modeli halisi bado. |
| DeepSeek Sparse Attention (DSA) yenye kiashiria cha haraka | 2025; B.5 | sehemu | Kiashiria cha haraka na umakini wake mchache wa top-k vina viini vya Metal vinavyolingana na rejea ya CPU kwenye mifano midogo ([`DSALightningIndexer.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexer.swift), [`DSALightningIndexerMetal.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift), [#864](https://github.com/goodmai/basalt/pull/864)), na bailing_hybrid hukubali kiashiria kupitia funguo za usanidi za `dsa_*`. Hakuna nakala huria ya 40B au chini inayobeba uzito wa kiashiria uliofunzwa, na `--attention-backend dsa` haijafunguliwa. |
| Umakini uliobanwa wa CSA + HCA (DeepSeek V4) | 2026 | bado | Hakuna ushahidi uliopatikana. |
| Mwelekeo wa aina nyingi bila kisimbaji (Gemma 4 12B Unified) | 2026 | sehemu | `gemma4_unified` imesajiliwa, na vipande vya picha huenda moja kwa moja kwenye kisimbuzi (`Gemma4UnifiedVisionEmbedder` katika [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)). Basalt hutuma sauti kupitia unukuzi ([`PipelineRunner.swift`](../../Sources/BasaltServer/REST/PipelineRunner.swift)), si kama vipande ghafi vya ms 40. |
| Vipachiko vya Kila Safu (PLE, Gemma 4 E2B/E4B) | 2026 | inaungwa mkono | Pembejeo za kila safu katika [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) na [`Gemma3nText.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma3nText.swift). gemma-4-e2b na e4b zimeorodheshwa katika [models](../models.md). |

### Mchanganyiko wa wataalamu na uelekezaji (MoE)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| MoE yenye malango machache na uelekezaji top-k (Jacobs MoE, Shazeer, Switch top-1, Mixtral top-2) | 1991, 2017, 2021, 2023 | inaungwa mkono | Uelekezaji wa SwitchGLU katika qwen3_moe, `mixtral` na Gemma 4 26B-A4B (kipimo cha dhahabu, [`GoldenLogitsTests.swift`](../../Tests/BasaltTests/GoldenLogitsTests.swift)). Kielekezaji kilichounganishwa ni [`FusedMoERouterKernel.swift`](../../Sources/BasaltInference/FusedMoERouterKernel.swift). Mixtral haipo kwenye jedwali lililothibitishwa la basalt, hivyo vipengele vyake vya `serve` hubaki vimezimwa ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). |
| Wataalamu wanaoelekezwa wenye mgawanyo mwembamba pamoja na wataalamu wa pamoja (DeepSeekMoE) | 2024 | inaungwa mkono | deepseek_v3. Flint ina wataalamu 512 wanaoelekezwa, top-10, pamoja na 1 wa pamoja ([#518](https://github.com/goodmai/basalt/issues/518)). Gemma 4 ina MLP ya pamoja. |
| Usawazishaji wa mzigo: hasara saidizi, na upendeleo bila hasara (DeepSeek-V3) | 2017, 2024; B.6 | sehemu | Ubashiri unatumia `e_score_correction_bias` iliyofunzwa ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)). Basalt haifunzi vielekezaji. |
| LatentMoE (Nemotron 3/3.5; toleo lililosawazishwa katika Kimi K3) | 2026; B.6 | inaungwa mkono | `NemotronLatentMoEMixer` yenye `fc1/fc2_latent_proj` ([`NemotronLightningModel.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningModel.swift), [#521](https://github.com/goodmai/basalt/issues/521)). Hakuna ushahidi uliopatikana kwa toleo lenye RMSNorm kabla ya mwelekeo wa juu. |
| Ubashiri wa MoE mchache sana, 3–6% ya uzito hai | 2025–2026 | inaungwa mkono | Utiririshaji wa wataalamu kutoka SSD, `--expert-streaming` ([`ExpertStreamingLoader.swift`](../../Sources/BasaltInference/ExpertStreamingLoader.swift), [#225](https://github.com/goodmai/basalt/issues/225), [#477](https://github.com/goodmai/basalt/issues/477), [#478](https://github.com/goodmai/basalt/issues/478)). Wataalamu hutiririka kiotomatiki wakati nafasi ya KV ni ndogo ([#793](https://github.com/goodmai/basalt/issues/793)). |
| Usambamba wa wataalamu kati ya vifaa (GShard) | 2020 | sehemu | [`ZeroBubbleAndExpertParallel.swift`](../../Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift) ([#568](https://github.com/goodmai/basalt/issues/568)) hairejelewi nje ya `Distributed/`. |

### Modeli za nafasi ya hali, umakini wa mstari na kanuni za delta (Loops/SSM)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Umakini wa mstari (Katharopoulos) | 2020 | sehemu | Ipo tu kupitia vizazi vyake vya delta vyenye malango (Gated DeltaNet, KDA). Hakuna umakini wa mstari wa ramani ya sifa ya kiini. |
| S4 na HiPPO | 2020–2021 | bado | Hakuna ushahidi uliopatikana. |
| SSM ya uchaguzi, Mamba | 2023 | inaungwa mkono | Aina ya modeli `jamba` ina kichanganyaji cha Mamba chenye `dt_proj` na `A_log` ([`Jamba.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Jamba.swift)). Haipo kwenye jedwali lililothibitishwa la basalt. |
| Mamba-2 na uwili wa SSD | 2024 | inaungwa mkono | nemotron_h (kipimo cha dhahabu), falcon_h1, mamba2 ([`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift), [`Mamba2.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Mamba2.swift)) |
| Kanuni ya delta hadi Gated DeltaNet (Fast Weight Programmers, DeltaNet, GDN) | 1991, 2021, 2024; B.7 | inaungwa mkono | Katika umbo lenye malango pekee, katika mseto wa qwen3_5/3.6/3.8 (Qwen3.8-27B imejaribiwa kwa kipimo cha dhahabu). Njia ya haraka ya Metal ni [`GatedDeltaFastPath.swift`](../../Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift). |
| Kimi Delta Attention (KDA) | 2025; B.7 | inaungwa mkono | bailing_hybrid (Ling-3.0) yenye kiini cha Metal cha KDA cha kila chaneli ([`BailingHybridKDAKernel.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridKDAKernel.swift), [#672](https://github.com/goodmai/basalt/issues/672)). Aina ya modeli `kimi_linear` yenyewe haijasajiliwa. Kwenye uzito halisi, `rapid-mlx/Ling-3.0-tiny-MLX-4bit` hufikia biti 1.09/baiti kwenye nathari na 0.15 kwenye msimbo ([#672](https://github.com/goodmai/basalt/issues/672), [#871](https://github.com/goodmai/basalt/pull/871)); vipengele vilivyobaki vya P3 (passkey, TTFT, kasi ya toleo) bado viko wazi. |
| Viini vya kizazi cha pili vya SSM na delta: Mamba-3 (MIMO, mipito changamano) na Gated DeltaNet-2 | 2026; B.7 | sehemu | `mamba3` ([`Mamba3Model.swift`](../../Sources/BasaltInference/Models/Mamba3/Mamba3Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) hupakia uzito halisi wa `state-spaces/mamba3-mimo-187m` (baada ya ubadilishaji salama wa `.bin` → safetensors) kwa kila tensa kukaguliwa, na katika float32 usimbuzi wake wa hatua unalingana na mkondo wa vipande ([#871](https://github.com/goodmai/basalt/pull/871)). Kwa kitenganishi tokeni cha Llama-3.1 hufikia biti 1.42/baiti kwenye nathari na 1.17 kwenye msimbo ([#847](https://github.com/goodmai/basalt/issues/847)); kuitumia bado kunahitaji ubadilishaji wa mikono wa `.bin` na uingizaji wa `model_type`. `gdn2` ([`GatedDeltaNet2Model.swift`](../../Sources/BasaltInference/Models/GatedDeltaNet2/GatedDeltaNet2Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) huendeshwa kwenye mfano mdogo pekee; hakuna nakala iliyopo. |
| LMs nyingine za kujirudia: RWKV-4…7, RetNet, xLSTM/mLSTM | 2023–2025; B.3 | sehemu | `rwkv7` ([`RWKV7Model.swift`](../../Sources/BasaltInference/Models/RWKV7/RWKV7Model.swift), [#840](https://github.com/goodmai/basalt/pull/840)) huendeshwa kwenye uzito halisi: `fla-hub/rwkv7-2.9B-world` hufikia biti 1.02/baiti kwenye nathari, kwa kitenganishi tokeni cha RWKV World ([#871](https://github.com/goodmai/basalt/pull/871)). `xlstm` ([`XLSTMModel.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)) huendeshwa kwenye uzito halisi: `NX-AI/xLSTM-7b` hufikia takriban biti 1.01/baiti kwenye nathari baada ya kuheshimu `force_bos_token_insert` ([#871](https://github.com/goodmai/basalt/pull/871)). Kizuizi chake cha sLSTM ni cha bandia na hakina nakala. RetNet haiungwi mkono. |
| Mseto wa 3:1 wa umakini wa mstari na kamili (Qwen 3.5/3.8) | 2026 | inaungwa mkono | Qwen3.8-27B ina safu 48 za GDN na safu 16 za umakini wenye lango na imejaribiwa kwa kipimo cha dhahabu. Picha za hali ya kujirudia huwezesha utumiaji upya wa kache ya maelekezo ([`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#79](https://github.com/goodmai/basalt/issues/79)). |
| Mseto wa Mamba-2, GQA na MoE (Jamba, Nemotron 3/3.5) | 2024–2026 | inaungwa mkono | nemotron_h na Nemotron-3.5-Lightning ([#521](https://github.com/goodmai/basalt/issues/521)) |
| Safu za mafunzo wakati wa majaribio: TTT, Titans, LaCT | 2024–2025; B.8 | sehemu | `ttt` (Linear na MLP), `titans` (MAC, MAG, MAL) na `lact` ([`TTTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TTTModel.swift), [`TitansModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TitansModel.swift), [`LaCTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/LaCTModel.swift), [#867](https://github.com/goodmai/basalt/pull/867)) husasisha uzito wa haraka ndani ya safu wakati wa ubashiri. Zinalingana na rejea za skela za CPU kwenye mifano midogo; hakuna mpangilio wa nakala ya chanzo uliounganishwa au kuendeshwa. |

### Topolojia ya kina (Loops)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Hyper-Connections (HC), mHC kwenye politopu ya Birkhoff, iHC | 2024–2026; B.8 | sehemu | `mhc`, `ihc` na `hyper_connection` ([`HyperConnectionModel.swift`](../../Sources/BasaltInference/Models/HyperConnection/HyperConnectionModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)), yenye mwelekeo wa Metal wa Sinkhorn–Knopp kwenye politopu ya Birkhoff ([`HyperConnectionSinkhornKernel.swift`](../../Sources/BasaltInference/Kernels/HyperConnectionSinkhornKernel.swift)). Imejaribiwa kwenye mifano midogo pekee; hakuna nakala huria ya 40B au chini inayotumia mHC au iHC. |
| Attention Residuals (AttnRes), umakini kando ya kina | 2026; B.8 | inaungwa mkono | Inkling 2 huelekeza umakini juu ya vizuizi vya baki vya safu 6 (`depthAttention` katika [`Inkling2Layers.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Layers.swift)), kwa usawa dhidi ya mlx-lm ([#755](https://github.com/goodmai/basalt/issues/755)). |
| Kina chenye mizunguko cha ushiriki wa uzito (Universal Transformer hadi LMs zenye mizunguko) | 2018–2026; B.9 | inaungwa mkono | Kiendeshi cha mzunguko cha Inkling 2 huendesha safu 6–17 mara tatu, kwa jumla ya ziara 48 za safu ([`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [#650](https://github.com/goodmai/basalt/issues/650)). |
| Huginn-0125, Ouro na Parallel Loop Transformer (usambamba mtambuka wa mizunguko) | 2025; B.9 | inaungwa mkono | Huginn-0125 (`huginn_raven`, [`HuginnModel.swift`](../../Sources/BasaltInference/Models/Huginn/HuginnModel.swift), [#838](https://github.com/goodmai/basalt/pull/838)), Ouro (`ouro`, [`OuroModel.swift`](../../Sources/BasaltInference/Models/Ouro/OuroModel.swift), [#832](https://github.com/goodmai/basalt/pull/832)) na LoopCoder-V2 (`iquestpltcoder`, [`PLTModel.swift`](../../Sources/BasaltInference/Models/PLT/PLTModel.swift), [#869](https://github.com/goodmai/basalt/pull/869)) huendeshwa kwenye uzito halisi; LoopCoder-V2 hufikia *perplexity* 1.93 kwenye msimbo kwa mizunguko 2 dhidi ya 15.5 kwa 1. KV ya pamoja ya mzunguko-0 ya PLT na dirisha linaloteleza lenye lango zimetekelezwa. Usambamba mtambuka wa mizunguko huendesha mizunguko yote ya hatua ya usimbuzi kama mkondo mmoja wa kundi ([#875](https://github.com/goodmai/basalt/pull/875)): LoopCoder-V2 husimbua kwa tok 46.7/s kwa mizunguko 2 dhidi ya 26.0 kwa mfululizo, kwa *perplexity* ileile. |
| Usimamishaji unaobadilika (ACT) na malango ya utokaji mapema (Ouro) | 2016, 2025; B.9 | inaungwa mkono | `--experimental-loop-exit <threshold>` ([`LoopExit.swift`](../../Sources/BasaltInference/Models/LoopExit.swift), [#820](https://github.com/goodmai/basalt/issues/820)): Ouro hutumia lango lake la utokaji lililofunzwa; Inkling 2 na Huginn hutumia utokaji bila mafunzo juu ya mabadiliko linganishi ya baki kati ya mikondo. Kwenye Huginn-0125, kizingiti 0.1 hutoa kasi ya usimbuzi ya mara 2.3 kwa +1.9% *perplexity* ([#849](https://github.com/goodmai/basalt/pull/849)). |
| Transfoma za upana unaobadilika za Hourglass, mifumo ya Matryoshka, usalama wa SafeBridge katika kina cha mizunguko | 2027 | bado | Hakuna ushahidi uliopatikana. Zana za mwelekeo wa kukataa zipo (`steer_search`, [research tools](../research-tools.md)) lakini hazifanyi kazi kwa kila kina cha mzunguko. |

### Urekebishaji wa kanuni na vichochezi (Basis)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| ReLU, ikiwemo ReLU ya mraba | 2010–2012 | inaungwa mkono | MLP ya `relu2` katika [`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift) |
| GELU/GeGLU, Swish/SiLU na SwiGLU | 2016, 2017, 2020; B.2 | inaungwa mkono | MLPs za Gemma hutumia GeGLU na MLPs za Qwen hutumia SwiGLU ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift), [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift)). |
| LayerNorm na RMSNorm | 2016, 2019; B.2 | inaungwa mkono | LayerNorm katika minara ya maono na visimbaji vya BERT. RMSNorm katika kila familia ya visimbuzi inayohudumiwa. |

### Viboreshaji na mafunzo (Optimisation)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Adam na AdamW | 2014, 2017 | inaungwa mkono | Adam huendesha wafunzaji wa unyonyaji maarifa, korpasi na LoRA ya sera-hai ([`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)). AdamW huendesha wafunzaji wa LeJEPA na benki ya maamuzi ([`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift)). |
| Viboreshaji vingine: AdaGrad, RMSProp, Adafactor, Shampoo/SOAP, viboreshaji vya biti-8 | 2011–2024; B.4 | sehemu | `--optimizer soap` ([`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [#853](https://github.com/goodmai/basalt/pull/853)) hufunza adapta za LoRA na iliendeshwa kwenye Gemma 4 12B (NLL iliyotengwa 5.954 → 3.010 katika hatua 20). AdaGrad, RMSProp na Adafactor zipo katika [MLXOptimizers](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Source/MLXOptimizers/Optimizers.swift), lakini basalt haiziundi. Hakuna ushahidi uliopatikana kwa Shampoo inayojitegemea au hali za biti-8. |
| Muon na MuonClip (Newton–Schulz, QK-Clip) | 2024–2025; B.4 | inaungwa mkono | `--optimizer muon` huendesha Matched-RMS Muon yenye Newton–Schulz ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [#840](https://github.com/goodmai/basalt/pull/840), [#853](https://github.com/goodmai/basalt/pull/853)) katika wafunzaji wa adapta (Gemma 4 12B NLL iliyotengwa 5.954 → 3.530 katika hatua 20). `--optimizer muonclip` hufungua QK-norms (au `q_proj`/`k_proj` nzito kwenye modeli zisizo na QK-norm) na kutumia QK-Clip ya kila hatua ([`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`QKClipController+AdapterSupport.swift`](../../Sources/BasaltInference/Training/QKClipController+AdapterSupport.swift), [#998](https://github.com/goodmai/basalt/issues/998)), ikirekodi mikunjo ya `maxLogit` ya kabla ya ukataji kwa kila hatua katika `adapter_provenance.json`; kwenye `mlx-community/gemma-4-e2b-it-4bit` (hatua 16, `lr=1e-3`), `--optimizer muonclip --qk-clip-tau 11.3` ilishusha NLL iliyotengwa 5.799 → 1.973 (kwa QK-norms zilizofunguliwa, dhidi ya 1.719 bila ukataji na 2.326 kwa Muon ya LoRA pekee) huku ikikata *logits* kurudi τ kila hatua (`maxLogit` kabla ya ukataji: hatua 0 `20.25` → hatua 3–15 `11.47–12.24`, dhidi ya kilele kisichokatwa `22.63`). |
| LoRA | 2021 | inaungwa mkono | `--adapter name=dir` ([#179](https://github.com/goodmai/basalt/issues/179)), `models distill`, MCP `train_experts`, na uingizaji wa PEFT wenye usafirishaji uliounganishwa ([#675](https://github.com/goodmai/basalt/issues/675)) |
| QLoRA: LoRA juu ya msingi uliokadiriwa | 2023 | inaungwa mkono | Adapta hufunzwa na kutoa huduma juu ya misingi ya biti-4, mxfp4 na nvfp4 ([#746](https://github.com/goodmai/basalt/issues/746), [#675](https://github.com/goodmai/basalt/issues/675)). |
| Unyonyaji maarifa, na unyonyaji wa kufikiri kwenda modeli nzito (R1) | 2015, 2025 | inaungwa mkono | `basalt models distill` kutoka mwalimu wa API, ikiwa na KD ya kiwango cha mfuatano na reverse KL ya `--on-policy` ([commands](../commands.md), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)) |
| RLHF kwa PPO (InstructGPT) | 2017, 2022 | bado | Hakuna ushahidi uliopatikana. |
| DPO | 2023; B.11 | inaungwa mkono | `basalt models train --dpo-pairs` hufunza LoRA kwa DPO ya nje ya mtandao ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [#840](https://github.com/goodmai/basalt/pull/840)). Kwenye Gemma 4 12B, hatua 4 zilipandisha ukingo wa mapendeleo kutoka 0 hadi 4.74. Hasara ya umbo la DPO pia huendeshwa kupitia MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO | 2024; B.11 | sehemu | `basalt models train --grpo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [#840](https://github.com/goodmai/basalt/pull/840)) hutumia usasishaji linganishi wa kikundi uliokatwa kwa PPO, uliothibitishwa kwenye mfano mdogo. Uendeshaji wa Gemma 4 12B ulitatua kila jaribio la hesabu, hivyo kila kikundi kilikuwa na faida sufuri na hakuna usasishaji uliotumika ([#822](https://github.com/goodmai/basalt/issues/822)). |
| RL yenye zawadi zinazothibitishwa (DeepSeek-R1-Zero) | 2025 | sehemu | `train_experts` hubakiza majibu tu ambayo mthibitishaji anakubali, hufunza LoRA, na kurejesha nyuma iwapo KL au PPL iliyotengwa inashuka ([`MLXInferenceEngine+LabTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabTrain.swift), [research tools](../research-tools.md#self-training-train_experts)). Usasishaji wa mwinuko wa sera kwenye zawadi zinazothibitishwa upo kupitia `--grpo`, lakini bado haujabadilisha uzito halisi (tazama GRPO). |
| Mnyororo wa mawazo, hali za kufikiri na ukokotoaji wakati wa majaribio | 2022, 2025 | inaungwa mkono | `--reasoning-effort`, bajeti za kufikiri ([`ThinkingSplitter.swift`](../../Sources/BasaltInference/ThinkingSplitter.swift)) na `--experimental-adaptive-thinking-budget` ([#41](https://github.com/goodmai/basalt/issues/41)) |
| Mafunzo sambamba ya data, tensa na bomba (ZeRO, Megatron, DDP) | 2019 | sehemu | [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) na [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) hazirejelewi nje ya `Distributed/`. |
| Mafunzo ya awali ya FP8 na DualPipe (DeepSeek-V3) | 2024 | nje ya upeo | Apple GPUs hazina hesabu za FP8, na DualPipe ni mawasiliano ya mafunzo ya awali ya nodi nyingi. |
| Mkondo wa nyuma uliorekebishwa wa BF16 FlashAttention (uwasilishaji wa ICLR 2027) | 2027 | bado | Hakuna ushahidi uliopatikana. Basalt hufunza adapta kupitia MLX SDPA. |

### Ukadiriaji wa vipimo na ubanaji

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Uzito wa NF4 (kutoka QLoRA) | 2023 | inaungwa mkono | `models convert --quantize nf4:32`, ya majaribio ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [#357](https://github.com/goodmai/basalt/issues/357)) |
| Uzito wa thamani tatu, BitNet b1.58 | 2024 | inaungwa mkono | `bitnet_b1_58` imesajiliwa ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). Bonsai 2 27B ya thamani tatu huendeshwa katika GB 7.4 ([`PrismHadamard.swift`](../../Sources/BasaltInference/PrismHadamard.swift), [models](../models.md)). |
| FP8 na MXFP8 | 2024 | sehemu | Safu za ModelOpt FP8 huingizwa kama biti-8 ya *affine*, na FP8 ya kila chaneli inakataliwa ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)). LoRA huendeshwa juu ya misingi ya mxfp8 ([#675](https://github.com/goodmai/basalt/issues/675)). Hakuna hesabu za FP8. |
| MXFP4 (asilia katika Kimi K3) | 2026 | inaungwa mkono | Malengo `mxfp4` na `macaq:mxfp4` ([`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)) |
| NVFP4 (Nemotron 3 Nano) | 2025 | inaungwa mkono | `models convert --to nvfp4` na uingizaji bila upotevu wa ModelOpt ([#677](https://github.com/goodmai/basalt/issues/677)) |
| Mafunzo yanayozingatia ukadiriaji wa vipimo na ya usahihi wa chini | 2024 | sehemu | Kuna kiini cha ukadiriaji bandia cha STE, [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) ([#616](https://github.com/goodmai/basalt/issues/616)), lakini CLI inakataa ubadilishaji wa QAT ([CHANGELOG 0.13.0](../../CHANGELOG.md)). Nakala za QAT zilizopo kama Gemma 4 QAT huendeshwa. |
| Upunguzaji kwa umuhimu wa daraja la pili (OBD, OBS) | 1990, 1993 | sehemu | Kiini cha fidia cha OBR [`OBRAndSharedBasisMoE.swift`](../../Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift) ([#552](https://github.com/goodmai/basalt/issues/552)) hakina kesi ya `QuantizationTarget`. |

### Kache ya KV na muktadha mrefu

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Ukadiriaji wa kache ya KV na kanda halisi (kuokoa KV ya kimataifa) | 2024–2026 | inaungwa mkono | `--kv-bits 4\|8\|auto\|k8v4` pamoja na `--kv-zones` ([`ZonedKVCache.swift`](../../Sources/BasaltInference/ZonedKVCache.swift), [commands](../commands.md)). `turbo*`, `polar4` na `kvarn` ni za majaribio. |
| Kumbukumbu ya KV yenye kurasa (vLLM PagedAttention) | 2023 | sehemu | Ushiriki wa KV wa mti wa kiambishi awali ([`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)) na KV ya makundi (`--batch-slots`, [`BatchKVCache.swift`](../../Sources/BasaltInference/BatchKVCache.swift)). Hakuna kigawaji cha kurasa za vizuizi. |
| Ring Attention kati ya vifaa | 2023 | bado | Hakuna ushahidi uliopatikana. |
| Unyeti wa awamu wa ubanaji wa KV kwa vipande (uwasilishaji wa ICLR 2027) | 2027 | sehemu | KV ya kanda za vikundi na majaribio ya *passkey* ya kina tofauti yapo (`--kv-zones`). Hakuna kinachochambua awamu ya tokeni dhidi ya mipaka ya vipande vya ubanaji. |

### Usimbuzi wa kubahatisha, wa tokeni nyingi na wa mtawanyiko

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Usimbuzi wa kubahatisha: rasimu na thibitisha | 2023–2026 | inaungwa mkono | Utafutaji wa maelekezo kwa `--speculative-lookup` ([`PromptLookupTokenIterator.swift`](../../Sources/BasaltInference/PromptLookupTokenIterator.swift), [#239](https://github.com/goodmai/basalt/issues/239), [#265](https://github.com/goodmai/basalt/issues/265)) na `--speculative-recycling` |
| Vichwa vya ubashiri wa tokeni nyingi, ikiwemo mchoraji wa kujirudia wa MTP (Nemotron 3.5) | 2024, 2026 | inaungwa mkono | `--mtp` ([`MTPSidecar.swift`](../../Sources/BasaltInference/MTPSidecar.swift)) inashughulikia Qwen 3.5/3.8 MTP ([`Qwen35MTP.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35MTP.swift)), mchoraji wa Nemotron ([`NemotronLightningMTP.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningMTP.swift)) na Inkling 2 DSpark ([#728](https://github.com/goodmai/basalt/issues/728)). Mchoraji wa Gemma 4 wa uma ([`Gemma4Assistant.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4Assistant.swift)) haujaunganishwa. |
| LMs za mtawanyiko kipande-kipande uliofunikwa (D3PM, SEDD, MDLM, LLaDA, Dream, Mercury) | 2021–2025; B.10 | inaungwa mkono | LLaDA-8B (`llada`, [`LLaDAModel.swift`](../../Sources/BasaltInference/Models/LLaDA/LLaDAModel.swift)) huendeshwa kwenye uzito halisi chini ya `--experimental-dllm` kupitia kiendeshi cha Fast-dLLM ([`FastDLLMRunner.swift`](../../Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift), [#832](https://github.com/goodmai/basalt/pull/832), [#833](https://github.com/goodmai/basalt/pull/833)) ikiwa na kiini kilichounganishwa cha umakini wa vizuizi viwili ([#840](https://github.com/goodmai/basalt/pull/840)). Dream na Mercury haziungwi mkono. `nemotron_labs_diffusion` ya uma inaendeshwa tu kwenye njia yake inayojirejelea. |
| LMs za mtawanyiko zenye mizunguko (LoopMDM, Looped UDLM) na VAR ya kipimo-kwa-kipimo kama mtawanyiko kipande-kipande (WACV 2027) | 2026–2027 | bado | Hakuna ushahidi uliopatikana. |

### Visimbaji vya maono na aina nyingi (Encoder)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| ViT | 2020 | inaungwa mkono | Minara ya VLM ([`Qwen3VL.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Qwen3VL.swift), [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)) ikiwa na jaribio la modeli halisi ([`VisionRealModelTests.swift`](../../Tests/BasaltTests/VisionRealModelTests.swift)) |
| Visimbaji linganishi vya picha–maandishi: CLIP, SigLIP, SigLIP 2 | 2021, 2023, 2025 | sehemu | Vinaonekana tu kama minara: CLIP-L ndani ya DeepSeek-OCR ([`DeepSeekOCR.swift`](../../Sources/BasaltInference/DeepSeekOCR.swift)) na SigLIP ndani ya PaliGemma na Idefics3 ([`Paligemma.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Paligemma.swift)). Hakuna njia ya vipachiko vya picha–maandishi au *zero-shot* na hakuna mafunzo linganishi. |
| MAE na DINO / DINOv2 / DINOv3 | 2021–2025 | bado | Hakuna ushahidi uliopatikana. |
| Familia ya JEPA: I-JEPA, V-JEPA 2, LeJEPA | 2023–2026 | sehemu | `basalt models train-jepa` hufunza LoRA ya LeJEPA na kielekezaji kwenye maandishi ya mitazamo mingi ([`LeJEPALoss.swift`](../../Sources/BasaltInference/LeJEPALoss.swift), [commands](../commands.md)). Hakuna JEPA ya picha au video. |
| LLMs asilia za aina nyingi zenye RoPE ya aina nyingi/3D (Llama 4 muunganiko wa mapema, Qwen-VL M-RoPE, Kimi K2.5) | 2024–2026 | inaungwa mkono | Familia za MLXVLM gemma4, qwen3_5, qwen3_vl, mistral3 na muse_glimmer. `mrope_section` ya Qwen3.8 inashughulikiwa katika uma. OCR inaendeshwa kwenye DeepSeek-OCR-2 na PaddleOCR-VL. Video hutumia [`Fractional3DMultimodalRoPE.swift`](../../Sources/BasaltInference/Video/Fractional3DMultimodalRoPE.swift). |

### Usemi na sauti ya njia mbili kamili (STT / TTS / STS)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| CTC | 2006; B.12 | sehemu | Kiini cha upatanisho wa lazima wa CTC (`Qwen3CTCAlignerCore` katika [`SpeechEnhancementAndAligner.swift`](../../Sources/BasaltInference/Speech/SpeechEnhancementAndAligner.swift)) bila njia ya HUDUMA |
| RNN-Transducer na TDT | 2012, 2023; B.12 | bado | Nemotron 3.5 Transcribe husimbua kwa LLM yake, si kwa kichwa cha transducer. |
| Kisimbaji cha Conformer na LLM ya sauti yenye utenganishaji wasemaji (Conformer, SALM / Voxtral, Nemotron 3.5 Transcribe) | 2020, 2025–2026; B.2 | inaungwa mkono | Nemotron 3.5 Transcribe huunganisha kisimbaji cha Conformer ([`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)), kitenganishi wasemaji Sortformer ([`NemotronTranscribeDiarizer.swift`](../../Sources/BasaltInference/NemotronTranscribeDiarizer.swift)) na LLM ya Nemotron-H nyuma ya `/v1/audio/transcriptions` ([#230](https://github.com/goodmai/basalt/issues/230)). Ina jaribio la modeli halisi ([`NemotronTranscribeTests.swift`](../../Tests/BasaltTests/NemotronTranscribeTests.swift)). |
| Whisper na ASR ya haraka (Parakeet-TDT, Canary, SenseVoice, GigaAM, Voxtral Realtime) | 2022–2026 | inaungwa mkono | `/v1/audio/transcriptions` huelekeza Whisper (`whisper`, [`Speech/Whisper`](../../Sources/BasaltInference/Speech/Whisper/), [#838](https://github.com/goodmai/basalt/pull/838)) na Parakeet-TDT ([`Speech/Parakeet`](../../Sources/BasaltInference/Speech/Parakeet/), [#839](https://github.com/goodmai/basalt/pull/839)) kupitia `SpeechRecognitionModel`, ikipimwa kwenye uzito halisi katika [#818](https://github.com/goodmai/basalt/issues/818). Hazina za Whisper za mlx-community bado zinahitaji `tokenizer.json` ([#851](https://github.com/goodmai/basalt/issues/851)). Canary, SenseVoice, GigaAM na Voxtral Realtime haziungwi mkono. |
| Visimbaji vya usemi vinavyojisimamia (wav2vec 2.0, HuBERT, WavLM) | 2019–2021 | bado | Hakuna ushahidi uliopatikana. |
| Modeli za mawimbi zinazojirejelea na za mtiririko (WaveNet, RealNVP, Glow, WaveGlow) | 2016–2018 | bado | Hakuna ushahidi uliopatikana. |
| *Vocoder* iliyofunzwa kwa GAN au kisimbuzi cha kodeki (HiFi-GAN, DAC) | 2020, 2023 | inaungwa mkono | ZONOS3-Mini husimbua kwa kisimbuzi cha mtindo wa DAC ([`Zonos3MiniCodec.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniCodec.swift), [`Zonos3MiniTests.swift`](../../Tests/BasaltTests/Zonos3MiniTests.swift)). Moduli za iSTFTNet na Vocos katika mifumo mingine ya TTS ni viunzi. |
| TTS isiyojirejelea yenye kibashiri cha muda (FastSpeech, VITS, Kokoro) | 2019, 2021, 2025 | sehemu | Moduli ya Kokoro-82M ([`KokoroMLXSynthesizer.swift`](../../Sources/BasaltInference/TTS/KokoroMLXSynthesizer.swift)) hupakia tu uzito ambao ufunguo na umbo lake linalingana na kiunzi chenye mbegu ([`TTSAudioConditioning.swift`](../../Sources/BasaltInference/TTS/TTSAudioConditioning.swift)). Hakuna jaribio la usawa lililopatikana. |
| Kodeki za neva za RVQ (SoundStream, EnCodec, Mimi), na Pocket TTS iliyojengwa juu ya Mimi | 2021–2026; B.12 | sehemu | Moduli za kodeki za mtindo wa Mimi na SNAC huanza kutoka uanzishaji wa nasibu `.tiny` ([`StreamingAudioCodecs.swift`](../../Sources/BasaltInference/Speech/StreamingAudioCodecs.swift)). `PocketTTSSynthesizer` ni kishikilia nafasi kinachooanisha herufi na misimbo kupitia kipachiko cha nasibu ([`SopranoAndPocketSynthesizers.swift`](../../Sources/BasaltInference/Speech/SopranoAndPocketSynthesizers.swift)). |
| Vitabu vya misimbo vya FSQ (CosyVoice 3) | 2025; B.12 | inaungwa mkono | ZONOS3-Mini hutumia DAC ya vichwa vingi ya FSQ ya vitabu 32 vya misimbo ([#525](https://github.com/goodmai/basalt/issues/525), [#527](https://github.com/goodmai/basalt/issues/527)). |
| TTS ya modeli ya lugha ya kodeki (VALL-E, Fish-Speech, Qwen3-TTS) | 2023–2026 | inaungwa mkono | ZONOS3-Mini huendesha uti wa mgongo wa Llama wa 1.6B juu ya tokeni za kodeki kwa RTF 0.23–0.26 ([`Zonos3MiniLM.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniLM.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Moduli ya Qwen3-TTS ([`Qwen3TTSSynthesizer.swift`](../../Sources/BasaltInference/TTS/Qwen3TTSSynthesizer.swift)) ni kiunzi. |
| TTS ya Flow-matching (F5-TTS, CosyVoice 3) | 2024–2025 | sehemu | [`CosyVoice3Modules.swift`](../../Sources/BasaltInference/TTS/CosyVoice3Modules.swift) ni kiunzi chenye mbegu kinachopakia uzito kwa juhudi bora. |
| LM ya usemi ya njia mbili kamili (Moshi pamoja na Mimi) | 2024; B.12 | sehemu | Kiendeshi cha kipindi cha njia mbili cha LFM2.5-Audio hakipakii uzito ([`LFM25AudioSessionRunner.swift`](../../Sources/BasaltInference/Speech/LFM25AudioSessionRunner.swift)). Sauti isiyotumia mikono ya programu ya Mac ni msururu wa SpeechAnalyzer, LLM na TTS ([#604](https://github.com/goodmai/basalt/issues/604)). |
| Njia mbili yenye maelekezo ya jukumu, njia mbili yenye miito ya zana, na Omni Thinker–Talker (PersonaPlex, NemotronLabs VoiceChat, Qwen-Omni) | 2025–2026; B.12 | bado | Hakuna ushahidi uliopatikana. |

### Uzalishaji wa picha na video (Diffusion / Video)

Mifumo ya nyuma ya picha na video imeelekezwa (`/v1/images/*`, `/v1/videos/*` katika [`RESTServer.swift`](../../Sources/BasaltServer/REST/RESTServer.swift)). Kila moja hujenga kiunzi chenye mbegu na kunakili tu safetensors ambazo ufunguo na umbo lake linalingana ([`ImageRunnerCore.swift`](../../Sources/BasaltInference/Image/ImageRunnerCore.swift), [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift)). Uwekaji masharti wa maandishi wa picha ni kipachikaji cha hashi ya Fourier ([`SharedTextEncoderBridge.swift`](../../Sources/BasaltInference/Image/SharedTextEncoderBridge.swift)). Hakuna jaribio la usawa la nakala halisi lililopatikana, hivyo mifumo hii inapewa hadhi ya sehemu.

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| VAE | 2013 | sehemu | Visimbuzi vya VAE katika viunzi vya picha na video ([`Causal3DVAE.swift`](../../Sources/BasaltInference/Video/Causal3DVAE.swift)) |
| GAN | 2014 | sehemu | Ubashiri pekee, wa visimbuzi vilivyofunzwa kwa GAN kama ZONOS3 DAC. Hakuna mafunzo ya kiushindani. |
| DDPM, DDIM, Score SDE na EDM | 2015–2022 | bado | Hakuna ubashiri wa ε wala kichukua-sampuli cha DDIM kilichopatikana. Vichukua-sampuli hujumuisha uwanja wa kasi. |
| Mwongozo bila kiainishaji (Classifier-free guidance) | 2022 | inaungwa mkono | ZONOS3 hutumia CFG 1.5 ([`Zonos3MiniSampling.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniSampling.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Viunzi vya picha na video pia huchukua skela ya mwongozo. |
| Mtawanyiko uliofichika wenye DiT na adaLN-Zero (LDM, DiT) | 2021–2022 | sehemu | [`ImageDiTModules.swift`](../../Sources/BasaltInference/Image/ImageDiTModules.swift) na [`PixelDiTModules.swift`](../../Sources/BasaltInference/Image/PixelDiTModules.swift) (kiunzi) |
| Rectified flow na flow matching | 2022; B.10 | sehemu | Vichukua-sampuli vya uwanja wa kasi katika [`S3DiTSynthesizer.swift`](../../Sources/BasaltInference/Image/S3DiTSynthesizer.swift) na [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) (kiunzi) |
| Vizuizi vya mikondo miwili na mmoja vya MMDiT, na uhariri ndani ya muktadha (SD3, FLUX.1, FLUX.1 Kontext / FLUX.2) | 2024–2025 | sehemu | `dualBlocks` na `singleBlocks` katika [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift). Uhariri wa picha rejea hupitia `/v1/images/edits` ([`ReferenceImageKVCache.swift`](../../Sources/BasaltInference/Image/ReferenceImageKVCache.swift), [#605](https://github.com/goodmai/basalt/issues/605)) (kiunzi). |
| REPA na DDT iliyotenganishwa | 2024–2026; B.10 | bado | Zote mbili ni upatanisho wa wakati wa mafunzo na sifa za DINOv2. Hakuna ushahidi uliopatikana. |
| DiT ya video juu ya 3D VAE ya kisababishi, ikiwemo kiondoa-kelele cha wataalamu wawili cha Wan 2.2 kinachobadilishwa na SNR (CogVideoX, HunyuanVideo, LTX-Video, Wan) | 2024–2025 | sehemu | `serve --video-model` na `/v1/videos/generations` ([`PhasedVideoRunnerActor.swift`](../../Sources/BasaltInference/Video/PhasedVideoRunnerActor.swift), [#608](https://github.com/goodmai/basalt/issues/608)–[#611](https://github.com/goodmai/basalt/issues/611)). DiT ya video huelekeza tokeni juu ya wataalamu wa jumla (wataalamu 4, top-2), bila swichi ya SNR ([`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift)). |
| DiT ya sauti–video ya mikondo miwili (LTX-2, LTX-2.5) | 2026 | sehemu | Mkondo wa pembejeo ya sauti katika [`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift). Saraka za `ltx_2_5_av` hugunduliwa na [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift) (kiunzi). |

### Utenganishaji tokeni na vipachiko

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Vitenganishi tokeni vya BPE na SentencePiece/Unigram | 2015, 2018 | inaungwa mkono | Vitenganishi tokeni vya swift-transformers vinahudumia kila modeli ([CHANGELOG 0.10.0](../../CHANGELOG.md)). |
| Vipachiko linganishi vya maandishi na utafutaji (InfoNCE/CPC, RAG) | 2018, 2020 | sehemu | `/v1/embeddings` na `/v1/rerank` ([#178](https://github.com/goodmai/basalt/issues/178)), pamoja na kache ya kisemantiki ya LANTERN ([#625](https://github.com/goodmai/basalt/issues/625)). Hakuna fahirisi ya utafutaji wala bomba la RAG lililopatikana. |

### Familia za modeli kinara (Majedwali A.2–A.3)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Familia zinazohudumiwa tayari: Qwen3 na Qwen 3.5/3.8, Gemma 4, Nemotron 3/3.5, GLM-4.5, Inkling 2 Mini | 2025–2026 | inaungwa mkono | Safumlalo zilizothibitishwa katika [`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift). Majaribio ya dhahabu yanafunika Gemma 4 26B-A4B, Qwen3.8-27B na nemotron_h. `glm4_moe` inatoka kwenye uma na haijathibitishwa. Inkling 2 ina usawa na mlx-lm ([#755](https://github.com/goodmai/basalt/issues/755)). |
| DeepSeek-V3 / R1 | 2024–2025 | inaungwa mkono | `deepseek_v3` ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)), haijathibitishwa katika basalt. Katika 671B inazidi kompyuta nyingi za Mac. |
| Kimi K2 | 2025 | sehemu | Mpangilio wa DeepSeek-V3 hupakia, lakini aina ya modeli `kimi_k2` haijaoanishwa. Kichanganuzi chake cha miito ya zana pekee ndicho kipo ([`ToolCallFormat.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLMCommon/Tool/ToolCallFormat.swift)). |
| Llama 4 Scout / Maverick | 2025 | bado | Hakuna aina ya modeli `llama4` katika kiwanda cha uma ([`LLMModelFactory.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/LLMModelFactory.swift)). |
| Modeli za juu zenye umakini mchache: DeepSeek-V3.2, GLM-5, DeepSeek V4 Pro, Kimi K3, Tencent Hy4 | 2025–2026 | bado | Hakuna aina ya modeli kwa familia hizi. DSA, Gated MLA na iHC zipo tu kama mifumo ya mifano midogo ([#864](https://github.com/goodmai/basalt/pull/864)), na CSA/HCA haipo. KDA na AttnRes zipo kando (bailing_hybrid, Inkling 2). |

### Mazingira yanayobadilika ya utekelezaji, vifurushi vya jozi, na miundo ya Mawimbi 12–17 (`BSL-101..402`)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| Mazingira yanayobadilika ya utekelezaji, topolojia ya kutangaza, na `.bslt` RFC-001 (`BSL-101..402`) | 2026–2027 | inaungwa mkono | `BSL-101` ([`TensorTopologyScanner.swift`](../../Sources/BasaltCore/Topology/TensorTopologyScanner.swift), [`ArchitectureIntrospector.swift`](../../Sources/BasaltCore/Topology/ArchitectureIntrospector.swift), `BSL-401` exotic IR), `BSL-103` ([`UMACapacityPlanner.swift`](../../Sources/BasaltCore/UMA/UMACapacityPlanner.swift), [`MemoryGovernor.swift`](../../Sources/BasaltInference/UMA/MemoryGovernor.swift)), `BSL-201` ([`DynamicGraphAssembler.swift`](../../Sources/BasaltInference/DynamicGraph/DynamicGraphAssembler.swift), [`LazyWeightStore.swift`](../../Sources/BasaltInference/DynamicGraph/LazyWeightStore.swift)), `BSL-202` ([`AdaptiveKVScheduler.swift`](../../Sources/BasaltInference/UMA/AdaptiveKVScheduler.swift)), `BSL-301`/`BSL-302` (`basalt explain`, `basalt lock`, [`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)), na `BSL-303` (kontena la `.bslt` [RFC-001](../rfc/RFC-001.md) lililopangwa kwa KiB 16 katika [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Mseto wa Qwen4 (`qwen4`, `qwen4_exp`: GDN + QSA, MACaQ, MTP, PLE) | 2026 | inaungwa mkono | [`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4ExpModel.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpModel.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), [`Qwen4ExpMTP.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpMTP.swift), na viini vya Metal vilivyounganishwa ([`Qwen4Primitives+Fused.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Primitives+Fused.swift)) zenye usawa wa MACaQ ([#1205](https://github.com/goodmai/basalt/issues/1205), [#1231](https://github.com/goodmai/basalt/pull/1231), [#1232](https://github.com/goodmai/basalt/pull/1232)). |
| Familia ya Gemma 4 (`gemma4`, `gemma4_unified`, QAT / MACaQ / PLE, MedGemma 2, CellGemma) | 2026 | inaungwa mkono | `Gemma4Text` / `Gemma4` (dirisha linaloteleza 5:1 + p-RoPE ya kimataifa 0.25, `K=V` [`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), PLE, `gemma-4-26B-A4B-it-qat-4bit` iliyothibitishwa kwa dhahabu, PV-MACaQ 3.2 bpw) pamoja na [`MedGemma2Profile.swift`](../../Sources/BasaltCore/MedGemma/MedGemma2Profile.swift) na [`CellGemmaProfile.swift`](../../Sources/BasaltCore/CellGemma/CellGemmaProfile.swift) ([#645](https://github.com/goodmai/basalt/issues/645), [#1235](https://github.com/goodmai/basalt/pull/1235)). |
| Inkling 2 P1–P3 (`inkling2`, `inkling2_loop`, AttnRes + DSpark + utokaji wa mzunguko) | 2026 | inaungwa mkono | [`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [`Inkling2Checkpoint.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Checkpoint.swift), [`Inkling2DSpark.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2DSpark.swift), [`Inkling2WindowKVCache.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2WindowKVCache.swift), na [`Inkling2LoopExit.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2LoopExit.swift) ikikamilisha usawa wa P1–P3 ([#650](https://github.com/goodmai/basalt/issues/650), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| GigaChat4 & DeepSeek-V1 (`gigachat4`, `deepseek`) | 2026 | inaungwa mkono | [`GigaChat4Model.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4Model.swift), [`GigaChat4Configuration.swift`](../../Sources/BasaltCore/Models/GigaChat4Configuration.swift), [`GigaChat4AttentionAndMoE.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4AttentionAndMoE.swift) ([#894](https://github.com/goodmai/basalt/issues/894)) na `DeepSeek-MoE v1` (`deepseek`, [#896](https://github.com/goodmai/basalt/issues/896), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Granite Docling V2 & DeepSeek-VL2 + Unlimited-SVG | 2026 | inaungwa mkono | [`GraniteDoclingModel.swift`](../../Sources/BasaltInference/Models/GraniteDocling/GraniteDoclingModel.swift) (`granite_docling_v2`, [`OCRRecipe.swift`](../../Sources/BasaltCore/OCR/OCRRecipe.swift)) na [`DeepseekVLV2Model.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2Model.swift) zenye uthibitishaji wenye mipaka wa Unlimited-SVG (`SVGStreamSanityHarness` / `SVGStreamValidator` katika [`DeepseekVLV2DeepEncoder.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2DeepEncoder.swift), [#1235](https://github.com/goodmai/basalt/pull/1235)). |

### Ukamilishaji wa uzito halisi wa Mawimbi 12–13 & `v0.18.0` (2026–2027)

| Utaratibu / aina ya modeli | Sura (mwaka) | Hadhi katika basalt | Mahali katika basalt |
|---|---|---|---|
| `Ideogram-4.6-dev` & `Kandinsky-ImageSR-2.0` (`ideogram_4_6`, `kandinsky_sr2`) | 2026 | inaungwa mkono | `Ideogram46Model` / `Ideogram46Synthesizer` yenye kisimbaji maandishi Qwen3-VL na usawa wa Flux2 VAE ([`Ideogram46Model.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Model.swift), [`Ideogram46Synthesizer.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Synthesizer.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1275](https://github.com/goodmai/basalt/pull/1275), [#1289](https://github.com/goodmai/basalt/pull/1289)) na `KandinskyImageSR2Model` / `KandinskyImageSR2Loader` yenye uelekezaji wa diffusers na nakala moja ya VAE ([`KandinskyImageSR2Model.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Model.swift), [`KandinskyImageSR2Loader.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Loader.swift), [#1259](https://github.com/goodmai/basalt/issues/1259), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1285](https://github.com/goodmai/basalt/pull/1285)). |
| `LTX-2.5` (48L AV-DiT + 3D VAE) & `Magenta-RT3` (`ltx_2_5_av`, `magenta_realtime_3`) | 2026 | inaungwa mkono | `LTX25RealTransformer` ya safu 48 ya uzito halisi + `LTX25RealVideoVAE` ([`LTX25RealTransformer.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealTransformer.swift), [`LTX25RealVideoVAE.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealVideoVAE.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)) na uzalishaji wa sauti ya mtiririko `Magenta-Realtime-3` ([`MagentaRealtime3Blocks.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Blocks.swift), [`MagentaRealtime3Checkpoint.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Checkpoint.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| `Mirage` & `Theta-3B` (`mirage`, `theta`) | 2026 | inaungwa mkono | Kipakiaji cha uzito halisi cha `Mirage` chenye kitenganishi tokeni `.cact`, maono `level_memory`/letterbox/dense pre-norm, na usawa wa `HadamardMLP` ([`MirageDecoder.swift`](../../Sources/BasaltInference/Models/Mirage/MirageDecoder.swift), [`MirageCheckpoint.swift`](../../Sources/BasaltInference/Models/Mirage/MirageCheckpoint.swift), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1288](https://github.com/goodmai/basalt/pull/1288)), pamoja na usawa wa kazi halisi wa `Theta-3B` ([`ThetaModel.swift`](../../Sources/BasaltInference/Models/Theta/ThetaModel.swift), [`ThetaAutoEncoder.swift`](../../Sources/BasaltInference/Models/Theta/ThetaAutoEncoder.swift), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| Ugawaji wa maono, mkao wa 3D & modeli za msingi za neva (`SAM3`, `SAM3DBody`, `UniversalBrain`) | 2026 | inaungwa mkono | Ukamilishaji wa uzito halisi wa `facebook/sam3` yenye ugeuzaji wa mkunjo wa OIHW ([`SAM3MaskDecoder.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3MaskDecoder.swift), [`SAM3Loader.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3Loader.swift)), `sam-3d-body-dinov3` ([`SAM3DBodyConfiguration.swift`](../../Sources/BasaltCore/Models/SAM3DBodyConfiguration.swift)), na `universal-brain-base` ([`UniversalBrainBaseModel.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseModel.swift), [`UniversalBrainBaseLoader.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseLoader.swift)) ([#1260](https://github.com/goodmai/basalt/issues/1260), [#1271](https://github.com/goodmai/basalt/pull/1271), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| LM inayojirejelea iliyofichika ya kihierarkia `PHOTON` (`photon`) | 2026 | inaungwa mkono | Ngazi za kihierarkia za U-Net zenye QK-Norm ya hiari kwa upcycling ya Qwen3, `L=1` `recGen`, mzunguko kamili wa kache chache, na uanzishaji wa daraja ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)). |
| `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)`, kiini cha Metal kilichounganishwa cha `MACaQ`, & `TS Solver v3 95%` | 2026 | inaungwa mkono | Utumiaji upya wa PromptCache ya `Qwen4-35B-A3B` na `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) `ForwardProbe` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287)); kiini cha Metal kilichounganishwa cha `MACaQ`, ukubali usiotegemea skela, sare za E2M1, ufunguaji wa 3D MoE GGUF, na mbadala wa W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)); na **TS Solver v3 95%** (umahiri wa 95.00% wa vikapu 7 `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |

**Jumla (imesasishwa kupitia Mawimbi 12–17 & `v0.18.0`, 2026-12-11): safumlalo 132 — inaungwa mkono 69, sehemu 41, bado 18, nje ya upeo 4.**

## **Marejeleo**

Fahirisi ya marejeleo inajumuisha **vyanzo vikuu 445 vilivyopewa nambari moja moja** (machapisho ya kisayansi, monografia za msingi na hazina huria za kipindi cha 1958–2027), vilivyopangwa kwa mpangilio wa kihistoria:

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

#### **Kazi zilizorejelewa**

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
