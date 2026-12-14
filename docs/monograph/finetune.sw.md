# **Mageuzi ya Kihistoria ya Mbinu za Urekebishaji Maalum (Fine-Tuning) za Mitandao Mikubwa ya Neva (2018–2027): Uainishaji, Mifumo ya Kihisabati, Vipimo Linganishi, na Itifaki**

**Mwandishi:** Aleksei Boklag · **Leseni:** maandishi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), orodha za msimbo MIT · Imechapishwa katika [basalt](https://github.com/goodmai/basalt), 3 Desemba 2026 · Sehemu ya II (muendelezo wa [Monografia ya 1](evo.sw.md)) · Kitabu cha matatizo: suala [#1075](https://github.com/goodmai/basalt/issues/1075) · Imetafsiriwa kutoka nakala asili ya Kirusi kwa msaada wa AI; [toleo la Kirusi](finetune.ru.md) ndilo rasmi. · Lugha: [Русский](finetune.ru.md) · [English](finetune.en.md) · [Français](finetune.fr.md) · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · **Kiswahili**

## **Utangulizi**

Mageuzi ya urekebishaji maalum (*fine-tuning*) wa mitandao mikubwa ya neva kati ya mwaka 2018 na 2027 yanawakilisha mabadiliko endelevu kutoka usasishaji wenye gharama kubwa wa vigezo vyote vya modeli hadi urekebishaji sahihi wa nafasi-ndogo za vipimo vidogo (*low-dimensional subspaces*), matriki asilia za biti-4 kwenye maunzi, na sera za kufikiri za nasibu (*stochastic reasoning policies*). Kichocheo kikuu cha mchakato huu kilikuwa ukuaji wa kipeo wa ukubwa wa miundo ya msingi—kutoka vigezo milioni 120 katika GPT-1 na bilioni 1.5 katika GPT-2 hadi bilioni 175 katika GPT-3 na makadirio ya trilioni 1.76 katika modeli za daraja la GPT-4 (kulingana na utafiti wa Wang et al., 2025)—ambao ulizidi kasi ya ukuaji wa uwezo wa VRAM wa viongeza-kasi na kipimo data cha kumbukumbu. Mbinu za Urekebishaji Maalum Wenye Ufanisi wa Vigezo (*Parameter-Efficient Fine-Tuning*, PEFT) ziliwezesha kurekebisha modeli za lugha, mtawanyiko (*diffusion*), na za aina nyingi (*multimodal*) kwa kazi maalum huku zikifunza chini ya 0.01–1% ya vigezo vyote, zikipunguza mahitaji ya VRAM mara 3–16, na mara nyingi zikifikia usawa au kuzidi Urekebishaji Maalum Kamili (*Full Fine-Tuning*, FFT).  
Kuorodhesha moja kwa moja machapisho zaidi ya elfu moja ndani ya ripoti moja ya uchambuzi hakuwezekani; kwa hiyo, msingi wa kijaribio wa utafiti huu umejengwa juu ya muhtasari wa vipande vya sayantometri, tafiti-kuu zilizopitiwa na wenzao, na vyanzo vya msingi vinavyojumuisha maelfu ya kazi za 2018–2026 (kufikia mwishoni mwa 2026, pamoja na mwelekeo wa kiviwanda uliothibitishwa ukiendelezwa hadi 2027). Jumla ya idadi ya machapisho ya kisayansi ya kila mwaka kuhusu uundaji wa modeli za lugha iliongezeka kutoka makala 3,050 mwaka 2020 hadi makala 96,922 mwaka 2025; mapitio maalum ya kimfumo kuhusu urekebishaji wa LLM na usahihi wa kiukweli (2021–2025) yaliorodhesha makala 818 za msingi katika IEEE Xplore, arXiv, ACM DL, ScienceDirect, na SpringerLink; na uchambuzi wa kibliometri wa modeli ndogo za lugha zinazotumia nishati kwa ufanisi (2021–2026) ulirekodi ongezeko kubwa kutoka makala 3 mwaka 2021 hadi 256 mwaka 2024 na 735 mwaka 2025. Makala ya msingi ya LoRA (Hu et al., 2021) ilikusanya manukuu zaidi ya 26,600 katika Semantic Scholar kufikia 2026, na makala ya QLoRA (Dettmers et al., 2023) karibu manukuu 6,500 (waandishi wenyewe wakifunza zaidi ya modeli 1,000 ndani ya mzunguko mmoja wa majaribio). Tafiti kuu za uainishaji katika *Nature Machine Intelligence* (Ding et al., 2023; manukuu 1,387), *arXiv:2403.14608* (Han et al., 2024; manukuu 837), *Artificial Intelligence Review* (Wang et al., 2025; mbinu zaidi ya 100), *IEEE TPAMI* (Xu et al., 2026), *TACL* (2026), na *Findings of EMNLP* (Ploner & Akbik, 2026) zinathibitisha kuwa matoleo ya familia ya LoRA yanachangia takriban 70% ya uvumbuzi wote wa kimbinu katika PEFT ya kisasa.  
Historia nzima ya urekebishaji maalum inagawanyika katika mawimbi matatu ya kiteknolojia. Wimbi la kwanza (2018–2022) lilitatua tatizo la mlipuko wa vigezo, likipiga hatua kutoka ufunguaji wa safu kwa safu na adapta za nyongeza za kizuizi (*bottleneck adapters*) hadi urekebishaji upya wa mstari usio na ucheleweshaji wa ubashiri (LoRA) na upatanisho wa mapendeleo ya binadamu kupitia RLHF/PPO. Wimbi la pili (2023–2024) lilishinda kizuizi cha VRAM na pengo la uboreshaji dhidi ya urekebishaji kamili kupitia ukadiriaji wa biti-4 (QLoRA), ugawaji wa daraja unaobadilika (AdaLoRA), mgawanyo wa uzito katika ukubwa na mwelekeo (DoRA), uanzishaji wa spektra (PiSSA, OLoRA), mwelekeo wa mwinuko (GaLore), na kuondoa modeli za zawadi au wakosoaji (DPO, ORPO, SimPO, GRPO). Wimbi la tatu (2025–2027) lilihamisha kitovu cha mvuto kutoka urekebishaji unaosimamiwa wa kawaida (SFT) kuelekea ujifunzaji wa uimarishaji juu ya zawadi zinazothibitishwa kwa kufikiri (RLVR: DeepSeek-R1, DAPO), mafunzo asilia ya biti-4 kwenye maunzi (NVFP4, MXFP4), uunganishaji unaobadilika wa adapta ndogo (MoE-LoRA, LoRA Soups), usanifu-pamoja wa ubanaji wa kache ya KV, na uchujaji mkali wa kiuchumi ambapo usasishaji wa uzito unaunganishwa na mageuzi ya kiotomatiki ya maelekezo (*prompt evolution*, DSPy + GEPA).

## **Uainishaji wa Mbinu za Urekebishaji Maalum**

Katika tafiti-kuu za 2023–2026, mgawanyo wa kawaida wa pande tatu wa PEFT (mbinu za nyongeza, za uchaguzi, na za urekebishaji upya) ulipanuliwa hadi madarasa saba ya kiutendaji, ukijumuisha pia uboreshaji wa kumbukumbu ya mwinuko, mafunzo yanayozingatia ukadiriaji wa vipimo (*quantization-aware training*), upatanisho wa sera, na uunganishaji wa adapta.

| Darasa la Mbinu | Utaratibu Mkuu | Mbinu Wakilishi | Sehemu ya Vigezo Vinavyofunzwa | Ucheleweshaji wa Ubashiri | Mapungufu Makuu |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Urekebishaji Kamili na Mwelekeo wa Mwinuko** | Kusasisha uzito wote $W \in \mathbb{R}^{d \times k}$ moja kwa moja au kupitia mwelekeo wa daraja la chini wa miinuko na hali za kiboreshaji | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100% (usasishaji wa daraja kamili) | Sufuri | Uwezo wa juu zaidi wa kujieleza bila kikomo cha daraja la chini, lakini hatari kubwa ya kusahau kwa janga |
| **2. Mbinu za Nyongeza (Moduli na Maelekezo Laini)** | Kuingiza safu mpya za mfululizo/sambamba ("vizuizi") au viambishi awali endelevu vinavyofunzwa huku msingi ukigandishwa | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0.02–6.0% | Kupungua kasi kwa 20–60% (isipokuwa (IA)³) | Umoduli wa juu, lakini huongeza ucheleweshaji wa ubashiri na matumizi ya dirisha la muktadha kwa viambishi awali |
| **3. Mbinu za Uchaguzi na Uchache** | Kufungua kikundi kidogo chembamba cha uzito uliopo au kufunza vinyago vichache katika kikoa cha nafasi au mawimbi madogo (*wavelet*) | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0.01–0.5% | Sufuri (baada ya kujumlisha) | Inaweza kuunda usasishaji wa daraja kamili (WaveFT), lakini miinuko michache ni migumu kuvekta kwenye maunzi |
| **4. Urekebishaji Upya (Familia ya LoRA)** | Kukadiria usasishaji wa uzito $\Delta W$ kama bidhaa ya matriki za daraja la chini, mgawanyo wa kanuni, au misingi ya spektra | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0.01–1.5% | Sufuri (baada ya kuunganisha $W_0 + \Delta W$) | Uwiano bora wa ubora na kasi; unyeti mkubwa kwa kiwango cha kujifunza na uchaguzi wa moduli (*all-linear*) |
| **5. Urekebishaji Unaozingatia Ukadiriaji wa Vipimo (Q-PEFT / FP4 QAT)** | Kuhifadhi msingi katika biti 2–4 kwa ufunguaji wa papo hapo (NF4) au uzidishaji asilia wa matriki wa biti-4 (NVFP4/MXFP4) | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0.1–1.5% (au 100% katika QAT) | Sufuri (kwa FP4 asilia au QA-LoRA) | Okoa hadi 75–79% ya VRAM, ingawa katika QLoRA ya kawaida kuunganisha moja kwa moja adapta ya biti-16 kwenye msingi wa biti-4 hupoteza usahihi |
| **6. Upatanisho wa Mapendeleo na Mafunzo ya Baada ya RL** | Uboreshaji wa sera kwenye mapendeleo ya jozi, mrejesho wa jozi mbili, au vithibitishaji vya hakika (RLVR) | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | Modeli kamili au LoRA (hadi $r = 1$) | Sufuri | RL hujumlisha vizuri zaidi kwa kufikiri changamano kuliko SFT (ambayo huelekea kukariri), lakini inahitaji udhibiti wa entropia |
| **7. Uunganishaji, Mchanganyiko, na Mageuzi ya Maelekezo** | Kuunganisha adapta huru katika nafasi ya uzito (*merging*), uelekezaji kwa kila tokeni (MoE-LoRA), au uundaji wa kimabadiliko wa maelekezo | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0% (*merging* / GEPA) au kielekezaji kidogo | Sufuri hadi kidogo sana | Hupunguza migongano ya kazi ("athari ya bembea") na mara nyingi hubadilisha mafunzo ya uzito kwenye seti ndogo za data |

Umuhimu wa kiutendaji wa uainishaji huu unatawaliwa na vikwazo vitatu vya kimfumo vya mafunzo ya mitandao ya neva: ukubwa wa hali za kiboreshaji (*optimizer states*), kumbukumbu ya uzito wa msingi na vichocheo (*activations*) wakati wa uenezaji nyuma (*backpropagation*), na ucheleweshaji wa utoaji huduma (*serving latency*). Katika tafiti za awali za 2019–2021, kupunguza idadi ya vigezo vinavyofunzwa mara nyingi kulilinganishwa na kuokoa kumbukumbu ya GPU kwa uwiano sawa. Hata hivyo, ukaguzi mkubwa wa kijaribio wa Lialin et al. (2023) na uchambuzi wa vichocheo wa Zhang et al. (2023) ulionyesha kuwa uhusiano huu si wa mstari: hata wakati 99.5% ya uzito wa mtandao wa msingi imegandishwa, uenezaji nyuma kupitia adapta bado unahitaji kuhifadhi vichocheo vya kati, huku msingi uliogandishwa wa vigezo 65B katika umbizo la biti-16 ukichukua takriban GB 130. Uondoaji wa mfululizo wa vikwazo hivi—kwanza hali za kiboreshaji, kisha hifadhi ya uzito wa msingi, kisha vichocheo, na hatimaye ubora wa kufikiri—ndio uliotawala mantiki nzima ya kihistoria ya maendeleo ya uwanja huu.

## **2018–2019: Ujifunzaji wa Uhamisho wa Jumla na Adapta za Kwanza za Nyongeza**

### **2018: ULMFiT na Kuzaliwa kwa Urekebishaji Thabiti wa Modeli za Lugha**

Kabla ya mwaka 2018, ujifunzaji wa uhamisho (*transfer learning*) katika uchakataji wa lugha asilia (NLP) ulibaki zaidi katika kuhamisha vipachiko tuli vya maneno (*static word embeddings*) kwenye safu ya kwanza ya mtandao. **ULMFiT** (*Universal Language Model Fine-Tuning*, Howard & Ruder, ACL 2018) ilionyesha kuwa modeli ya lugha iliyofunzwa awali inaweza kurekebishwa maalum kutoka mwanzo hadi mwisho kwa uthabiti kwenye kazi lengwa bila kusahau kwa janga (*catastrophic forgetting*). Waandishi waliunda itifaki ya hatua tatu (mafunzo ya awali ya kikoa cha jumla → urekebishaji wa modeli ya lugha kwa maandishi ya kikoa → urekebishaji wa kiainishaji) na kuanzisha mbinu tatu za kialgoriti zilizokuwa desturi ya kawaida:

> 1. **Urekebishaji wa Kutofautisha (Discriminative Fine-Tuning).** Kwa sababu safu za chini hunasa sifa za jumla za kilugha ilhali safu za juu husimba semantiki ya kikoa, vigezo $\theta$ hugawanywa katika safu $\{\theta^1, \dots, \theta^L\}$ zenye viwango vya kujifunza vinavyopungua kijiometri:
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> Kigawaji kilichopimwa kijaribio cha 2.6 hulinda uwakilishi wa msingi wa safu za chini dhidi ya uharibifu.  
> 2. **Viwango vya Kujifunza vya Pembetatu Inayoinama (Slanted Triangular Learning Rates, STLR).** Kiwango cha kujifunza $\eta_t$ kwanza hupanda kimstari katika sehemu $\text{cut\_frac}$ ya mizunguko (kwa kawaida 0.1 ya hatua zote $T$) na kisha hushuka taratibu kwa uwiano wa chini-kwa-juu $\text{ratio}$ (kwa kawaida 32):
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{if } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{otherwise} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> Ratiba hii iliweka kiwango cha kawaida kwa ratiba za kisasa za kupasha moto na kushusha (*warmup-plus-decay*) kiwango cha kujifunza.  
> 3. **Ufunguaji wa Hatua kwa Hatua (Gradual Unfreezing).** Wakati wa hatua ya uainishaji, mafunzo huanza na safu ya mwisho pekee ikiwa imefunguliwa, baada ya hapo safu moja ya ziada ya chini hufunguliwa katika kila mzunguko (*epoch*).

Katika vipimo sita vya uainishaji wa maandishi, ULMFiT ilipunguza viwango vya makosa kwa 18–24% (ikiwemo 23.7% kwenye AG News), na kwa mifano 100 tu yenye lebo ililingana na ubora wa kufunza kuanzia mwanzo kwenye seti ya data kubwa mara 100.

### **2019: Adapta za Nyongeza za Houlsby (Bottleneck Adapters)**

Sekta ilipohama kwenda kwenye transfoma (BERT, GPT-2), urekebishaji kamili ulionekana kutoa nakala tofauti ya uzito yenye ukubwa wa gigabaiti nyingi kwa kila kazi. Mwaka 2019, Neil Houlsby na waandishi wenza (ICML 2019) walianzisha **Adapter Tuning** (adapta za Houlsby, *AdapterH*)—mbinu ya kwanza ya kimfumo ya PEFT kwa miundo ya transfoma.  
Uzito wote asili wa mtandao unagandishwa, na moduli ndogo zenye muundo wa kizuizi (*bottleneck*) na muunganisho wa baki (*residual connection*) zinaingizwa baada ya safu-ndogo za umakini-binafsi (*self-attention*) na FFN:  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

ambapo matriki $W_{\text{down}} \in \mathbb{R}^{d \times r}$ hubana uwakilishi uliofichika $h \in \mathbb{R}^d$ kuwa kipimo $r \ll d$, $f(\cdot)$ ni kichochezi kisicho cha mstari, na $W_{\text{up}} \in \mathbb{R}^{r \times d}$ hurejesha kipimo asilia. Uanzishaji karibu na sufuri wa uzito wa adapta unahakikisha kuwa mwanzoni kizuizi kinafanya kazi karibu kama ramani ya utambulisho (*identity mapping*). Kwa kufunza 0.1–6% ya vigezo, adapta za Houlsby zililingana na urekebishaji kamili. Toleo jepesi zaidi, **AdapterP** (Pfeiffer et al., 2020/2021), lilibakiza adapta moja tu baada ya FFN na LayerNorm. Hata hivyo, uchambuzi linganishi uliofuata ulifichua mapungufu mawili makubwa ya familia hii: AdapterP ilibaki nyuma ya AdapterH kwa hadi pointi 15 za asilimia kadri ukubwa wa modeli ulivyoongezeka, na uingizaji wa mfululizo wa safu uliongeza ucheleweshaji wa ubashiri kwa 20–60%.

## **2020: Urekebishaji Mchache na Nadharia ya Kipimo Kidogo cha Ndani**

Mwaka 2020, mielekeo miwili mipya iliibuka: usasishaji mchache wa uchaguzi wa uzito uliopo na uthibitisho wa kinadharia wa kubana nafasi ya urekebishaji. Katika **Diff Pruning** (Guo et al., ACL 2020/2021), uzito uliosasishwa huandikwa kama $\theta = \theta_0 + \delta$, ambapo makadirio yanayonyumbulika kwa kinyumbuo ya kanuni ya $L_0$ huwekwa kwenye vekta ya mabadiliko $\delta$ kupitia vinyago vya nasibu:

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

Ingawa takriban 0.5% tu ya vigezo hubadilishwa baada ya mafunzo, mafunzo yenyewe yanahitaji kuhifadhi vinyago vizito na miinuko ya kipimo kamili (hadi 200% ya idadi ya vigezo vya msingi), jambo lililozuia matumizi yake ya kiutendaji. Mwaka huohuo, Zhao et al. (EMNLP 2020) walionyesha utendaji wenye ushindani kwa kujifunza vinyago vya jozi mbili (*binary masks*) juu ya modeli za lugha zilizogandishwa.  
Mafanikio makuu ya kinadharia ya mwaka huo yalikuwa makala ya Aghajanyan et al. **"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning"** (2020 / ACL 2021). Kwa kuboresha vekta fupi $\theta^d \in \mathbb{R}^d$ inayoelekezwa katika nafasi kamili ya uzito $\mathbb{R}^D$ kupitia mageuzi ya Fastfood ($\theta^D = \theta_0^D + P(\theta^d)$—mpango wa Intrinsic SAID), waandishi walipima kipimo cha ndani $d_{90}$ (idadi ndogo zaidi ya nyuzi za uhuru zinazohitajika kufikia 90% ya ubora wa urekebishaji kamili). Kwa RoBERTa-base (vigezo milioni 125), $d_{90}$ ilikuwa vigezo 896 pekee (dhidi ya milioni 0.3 katika LoRA iliyofuata), na kadri ukubwa wa mafunzo ya awali ya modeli ulivyoongezeka, ndivyo kipimo chake cha ndani kilivyopungua *zaidi* kwenye kazi za baadaye. Kanuni hii ilitandika njia moja kwa moja kwa mafanikio ya kidhana ya mwaka 2021.

## **2021: Mapinduzi ya LoRA, Urekebishaji wa Uchaguzi, na Maelekezo Laini**

### **LoRA (Low-Rank Adaptation, Hu et al.)**

Mnamo Juni 2021, watafiti wa Microsoft Research walichapisha **LoRA** (ICLR 2022), ambayo ikawa kiwango cha msingi cha urekebishaji maalum wenye ufanisi wa vigezo. Ikihamisha nadharia ya kipimo kidogo cha ndani kwenda kwenye *nyongeza* $\Delta W$ ya kila matriki ya mstari $W_0 \in \mathbb{R}^{d \times k}$ ya transfoma, LoRA hugandisha $W_0$ na kuwakilisha usasishaji kama bidhaa ya matriki mbili za daraja la chini $B \in \mathbb{R}^{d \times r}$ na $A \in \mathbb{R}^{r \times k}$ zenye $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

Hapa $\alpha$ ni kigezo-kuu cha skela (mara nyingi kikiwekwa kuwa 16/32 au kwa uwiano na daraja kama $\alpha = 2r$) ambacho hudumisha uthabiti wa ukubwa wa usasishaji kadri $r$ inavyobadilika.  
Uanzishaji umebuniwa ili mafunzo yaanze yakiwa sawa kabisa na modeli ya msingi: $A$ hujazwa kelele ya nasibu ya Gaussian (au usambazaji sawa wa Kaiming katika maktaba ya Hugging Face PEFT) na $B$ hujazwa sufuri kabisa, na kutoa $\Delta W = BA = 0$ katika hatua ya sufuri. Faida yake kuu ya kiuhandisi ilikuwa mstari wa mageuzi: mara tu mafunzo yanapokamilika, adapta hujikunja kihisabati ndani ya uzito wa msingi:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

ikitoa **ucheleweshaji sifuri wa ubashiri**—modeli huendeshwa kwa kasi ileile kabisa kama mtandao asilia. Kwa mtazamo wa mienendo ya uboreshaji, miinuko kuhusiana na matriki za adapta huchukua umbo:

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

Kwa kiwango kidogo cha kujifunza $\eta$, mabadiliko halisi ya matriki kwa kila mzunguko yanakaribia $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$, ikimaanisha kuwa LoRA hufanya kazi kihisabati kama kibana-kimya cha miinuko kamili ya safu ya msingi.  
Kwenye GPT-3 175B, kutumia LoRA ($r = 4$ kwenye mielekeo ya $W_q, W_v$) kulipunguza vigezo vinavyofunzwa mara 10,000 (hadi milioni 4.7, takriban 0.003–0.01% ya msingi), kulipunguza VRAM ya mafunzo mara 3 (kutoka TB 1.2 hadi GB 350), kulipunguza ukubwa wa faili ya nakala (*checkpoint*) kutoka GB 350 hadi MB 35 (kuruhusu adapta 100 maalum kutoshea katika GB 354 badala ya TB 35), na kuharakisha mafunzo kwa takriban 25% (kasi kwenye V100 ilipanda kutoka tokeni 32.5 hadi 43.1 kwa sekunde). Wakati huohuo, kwenye MNLI-matched LoRA ilipata 91.7% dhidi ya 89.5% kwa urekebishaji kamili.

### **Mielekeo Sambamba ya 2021: BitFit, Prefix/Prompt Tuning, Compacter, na FishMask**

Mwaka huohuo matawi mbadala ya PEFT yaliibuka yaliyofanikisha urekebishaji bila mgawanyo wa matriki ya uzito. **BitFit** (Ben-Zaken et al., 2021 / ACL 2022) ilionyesha kuwa kufungua vekta za upendeleo (*bias vectors*) pekee—takriban 0.05–0.1% ya vigezo—hufikia matokeo yenye ushindani katika NLU. **Prefix-Tuning** (Li & Liang, 2021) iliweka vekta endelevu za kiambishi awali zinazofunzwa $P_K, P_V \in \mathbb{R}^{l_p \times d}$ mbele ya funguo na thamani za kila safu ya umakini—$\text{Attn}(Q, [P_K; K], [P_V; V])$—ikitumia mtandao msaidizi wa MLP wakati wa mafunzo ili kuimarisha mlingano. **Prompt Tuning** (Lester et al., 2021) ilirahisisha wazo hili hadi "tokeni laini" (*soft tokens*) kwenye pembejeo ya mtandao pekee (~0.1% ya vigezo), ikionyesha kuwa pengo na urekebishaji kamili hutoweka juu ya vigezo 10B, huku **P-Tuning** (Liu et al.) ikiongeza uwekaji nyumbufu wa maelekezo kwa kisimbaji cha LSTM. Hatimaye, **Compacter** (Karimi Mahabadi et al., 2021) ilibana adapta hadi 0.05–0.07% ya vigezo kupitia bidhaa za Kronecker za kihiperkompleksi, na **FishMask** (Sung et al., 2021) ilitumia makadirio ya ulalo ya matriki ya taarifa ya Fisher kufunza kwa uchaguzi 0.01–0.5% ya uzito muhimu zaidi.

## **2022: Kuunganisha PEFT, Skela ya Vichocheo, na Kuzaliwa kwa RLHF**

### **Mtazamo Mmoja wa PEFT, (IA)³, DyLoRA, na Bidhaa za Tensa**

Mwaka 2022, **Towards a Unified View of Parameter-Efficient Transfer Learning** (He et al., ICLR 2022) iliunganisha adapta, Prefix-Tuning, na LoRA katika uundaji mmoja wa kihisabati unaobadilisha hali zilizofichika kupitia $h \leftarrow h + s \cdot \Delta h$. Hii ilizaa miundo mseto kama **MAM Adapter** (ikiunganisha adapta sambamba zenye skela katika FFN na viambishi awali katika umakini; vigezo 0.5%) na **UniPELT** (Mao et al., ACL 2022; muunganiko wenye malango wa LoRA, viambishi awali, na adapta; vigezo 1.0%), ingawa majaribio huru baadaye yalifichua unyeti ulioongezeka wa vigezo-kuu chini ya mazingira yenye rasilimali chache.  
Sambamba na hilo, mifumo mitatu mikubwa mbadala ya uparameta iliibuka. **(IA)³** (*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022) ilibadilisha adapta za matriki kwa urekebishaji skela wa kipengele-kwa-kipengele wa vichocheo kupitia vekta tatu zinazojifunzwa $l_k, l_v, l_{\text{ff}}$:

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

Kwa kutumia 0.02% pekee ya vigezo, (IA)³ ilionyesha kuwa PEFT ya mifano michache (*few-shot*) inazidi ujifunzaji ndani ya muktadha (*in-context learning*) kwa usahihi huku ikiwa nafuu zaidi wakati wa ubashiri. **DyLoRA** (Valipour et al., 2022) ilianzisha ukataji wa nasibu wa daraja (sawa na *Nested Dropout*), ikifunza jozi moja ya $(A, B)$ kwa wakati mmoja katika masafa ya madaraja $b \in [1, r_{\max}]$ bila kurudia mafunzo. Uwezo zaidi wa kujieleza wa kialjebra ulitoka kwa **LoHa** (bidhaa ya Hadamard ya vipengele vya daraja la chini) na **KronA** (bidhaa ya Kronecker, vigezo 0.07%).

### **InstructGPT na Kuibuka kwa RLHF/PPO**

Mwaka 2022, lengo lenyewe la urekebishaji maalum lilipitia mabadiliko makubwa. Utafiti wa **InstructGPT** wa OpenAI (Ouyang et al., 2022) ulionyesha kuwa urekebishaji unaosimamiwa (SFT) pekee hautoshi kufuata nia changamano za mtumiaji, na ukaanzisha mchakato wa hatua tatu wa **RLHF** (*Reinforcement Learning from Human Feedback*):

> 1. **Urekebishaji Unaosimamiwa (SFT)** kwenye mifano ya wataalamu ili kupata sera ya msingi $\pi_{\text{SFT}}$.  
> 2. **Mafunzo ya Modeli ya Zawadi** $r_\phi(x, y)$ kwenye jozi za majibu yaliyopangwa na binadamu $(y_w \succ y_l \mid x)$ chini ya modeli ya Bradley–Terry:
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **Uboreshaji wa Sera kupitia PPO (PPO-ptx):** kuongeza zawadi iliyobashiriwa pamoja na adhabu ya KL dhidi ya kuchepuka kutoka $\pi_{\text{ref}} = \pi_{\text{SFT}}$ (kuzuia udanganyifu wa zawadi) pamoja na mchanganyiko wa miinuko ya mafunzo ya awali:
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

Matokeo yalikuwa ya kishindo: watathmini wa kibinadamu walipendelea majibu kutoka kwa modeli ya InstructGPT ya 1.3B iliyopatanishwa kuliko GPT-3 ya msingi ya 175B. Hata hivyo, hitaji la kushikilia modeli nne nzito kwenye kumbukumbu kwa wakati mmoja (sera, modeli rejea, modeli ya zawadi, na mkosoaji) na kutokuwa thabiti kwa PPO vilichochea wimbi la urahisishaji mwaka 2023–2025.

## **2023: Ukadiriaji wa Vipimo (QLoRA), Madaraja Yanayobadilika (AdaLoRA), Muktadha Mrefu, DPO, na Uunganishaji wa Adapta**

Kufuatia kutolewa kwa uzito huria wa LLaMA, mwaka 2023 ulileta mafanikio makubwa katika nyanja tano kwa wakati mmoja: bajeti ya daraja inayobadilika, mafunzo ya biti-4 kwenye GPU moja, upanuzi wa muktadha, upatanisho wa mapendeleo bila mkosoaji, na uunganishaji wa adapta.

### **AdaLoRA: Ugawaji wa Bajeti ya Daraja Unaobadilika (Zhang et al., ICLR 2023)**

LoRA ya kawaida hutoa daraja sawa la kudumu $r$ kwa kila safu na matriki $(W_q, W_k, W_v, W_o, \text{MLP})$, ingawa moduli hutofautiana sana katika mchango wao kwenye urekebishaji. **AdaLoRA** (Zhang et al., 2023) huparameta usasishaji katika umbo linaloiga mgawanyo wa thamani za kipekee (*singular value decomposition*, SVD) bila kuhitaji SVD halisi ya gharama kubwa katika kila hatua:

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

ambapo $P \in \mathbb{R}^{d_1 \times r}$ na $Q \in \mathbb{R}^{r \times d_2}$ huwakilisha vekta za kipekee za kushoto na kulia, na $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ ni matriki ya ulalo ya thamani za kipekee. Ulalo (*orthogonality*) unatekelezwa kupitia adhabu katika hasara:

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

Umuhimu wa kila utatu $(P_{*, i}, \lambda_i, Q_{i, *})$ hupimwa kupitia bidhaa ya uzito na mwinuko $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$. Ili kukandamiza kelele za nasibu, unyeti uliolainishwa kipeo $\bar{I}^{(t)}$ na makadirio ya kutokuwa na uhakika $U^{(t)}$ huletwa:

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

Alama ya kipengele inayotokana $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ hujumuishwa kwa kila utatu. Kuanzia na daraja la awali la juu $r_{\text{init}}$, mpangaji wa kimataifa hupunguza taratibu $\lambda_i$ zisizo muhimu zaidi hadi sufuri katika safu "za ziada," akigawa upya bajeti kwa vizuizi muhimu vya FFN na safu za juu za umakini. Kwenye DeBERTaV3-base (GLUE), AdaLoRA (vigezo milioni 1.27) ilifikia wastani wa 89.46% dhidi ya 88.50% kwa LoRA (milioni 1.33) na 88.25% kwa urekebishaji kamili, na katika bajeti chini ya 0.1% ya vigezo ilifikia +1.2% F1 kwenye SQuAD 2.0.

### **QLoRA: Udemokrasia wa Biti-4 wa Urekebishaji Maalum (Dettmers et al., NeurIPS 2023)**

Ingawa LoRA ilipunguza sana kumbukumbu ya hali za kiboreshaji, kupakia modeli ya msingi yenyewe katika BF16 kulibaki kuwa kizuizi kikuu. **QLoRA** (Dettmers et al., Mei 2023) ilishusha mahitaji ya VRAM ya kurekebisha modeli ya 65B kutoka zaidi ya GB 780 hadi chini ya GB 48, ikiwezesha mafunzo kwenye GPU moja bila kushusha ubora wa mafunzo ya biti-16. QLoRA inategemea uvumbuzi mitatu:

> 1. **4-bit NormalFloat (NF4).** Aina ya data ya biti-4 iliyo bora zaidi kinadharia ya taarifa kwa uzito uliosambazwa kawaida $\mathcal{N}(0, \sigma^2)$. Tofauti na INT4 ya usawa, viwango 16 vya ukadiriaji vya NF4 vinajengwa kutokana na kwantili za usambazaji wa kawaida wa kiwango (viwango 7 hasi, sufuri halisi, na viwango 8 chanya vilivyosawazishwa kwa $[-1, 1]$), vikijikita na ubora wa juu karibu na sufuri:
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> Viwango 16 vilivyokokotolewa vya NF4: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **Ukadiriaji Mara Mbili (Double Quantization, DQ).** Kwa ukadiriaji wa kizuizi chenye ukubwa wa 64, vigezo vya skela vya FP32 $c_2^{\text{FP32}}$ hutumia $32 / 64 = 0.500$ biti kwa kila kigezo. Kukadiria upya vigezo vya skela vyenyewe kuwa FP8 ya biti-8 katika vizuizi vya 256 kwa kutumia vigezo vya ngazi ya pili $c_1^{\text{FP32}}$ hupunguza mzigo wa ziada hadi $8/64 + 32/(64 \cdot 256) \approx 0.127$ biti kwa kila kigezo—kuokoa halisi biti 0.373 kwa kila kigezo, au takriban GB 3.03 kwa modeli ya 65B.  
> 3. **Viboreshaji Vinavyotumia Kurasa (Paged Optimizers).** Kutumia CUDA Unified Memory kuhamisha kiotomatiki hali za kiboreshaji cha AdamW kwenda RAM ya mfumo wakati wa kilele cha vichocheo (*gradient checkpointing* kwenye mifululizo mirefu) na kuzirudisha VRAM wakati wa hatua ya kiboreshaji.

Wakati wa mikondo ya mbele na nyuma, uzito hufunguliwa papo hapo kutoka NF4 kwenda aina ya ukokotoaji BF16, huku miinuko ya uzito ikikokotolewa pekee kwa adapta za biti-16 $L_1, L_2$:

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

Katika wastani wa MMLU wa mifano 5 kwenye LLaMA 7B–65B (Alpaca na FLAN v2), QLoRA yenye NF4+DQ ilifikia 53.1% dhidi ya 53.0% kwa BF16 na 52.2% kwa FP4, huku modeli iliyorekebishwa ya **Guanaco 65B** ikifikia 99.3% ya ubora wa ChatGPT kwenye Vicuna ndani ya saa 24 kwenye GPU moja.  
Kikwazo muhimu cha QLoRA ya kawaida kilibaki kuwa upotevu wa usahihi wakati wa kuunganisha moja kwa moja adapta ya biti-16 katika msingi wa biti-4 (ikihitaji kupakia upya msingi wa BF16 ili kuunganisha), pamoja na kutokutana katika hali ya biti-2 kutokana na kosa la awali la ukadiriaji $W - q_N(W)$. Mwishoni mwa 2023, suluhu mbili mahususi ziliibuka. **LoftQ** (Li et al., Oktoba 2023 / ICLR 2024) hubadilishana kwa kujirudia ukadiriaji wa baki na uanzishaji wa adapta wa SVD kabla ya mafunzo:

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

Katika hali ya biti-2 NF2 kwenye DeBERTaV3-base, LoftQ ilitoa zaidi ya +8 pp kwenye MNLI (87.3–88.0% dhidi ya 76.5–79.9% kwa QLoRA) na kukutana kwa uthabiti kwenye CoLA (59.1–60.5), ambapo QLoRA ilishindwa kukutana. Kwa upande wake, **QA-LoRA** (Xu et al., 2023 / ICLR 2024) ilioanisha kipimo cha adapta na vikundi vya ukadiriaji, ikiwezesha uunganishaji wa uzito moja kwa moja katika nafasi iliyokadiriwa bila kurudi kwenye FP16.

### **Uvumbuzi Mwingine Mkuu wa 2023: Vichocheo, Ubanaji, Muktadha Mrefu, DPO, na Uunganishaji**

Sambamba na QLoRA na AdaLoRA, watafiti waliziba vikwazo vingine vitano vya kimfumo. **LoRA-FA (Frozen-A)** (Zhang et al., Agosti 2023) ilishughulikia kumbukumbu ya *vichocheo*: kugandisha matriki $A$ iliyoanzishwa nasibu na kufunza $B$ pekee kunahitaji kuhifadhi mwelekeo uliobanwa $XA \in \mathbb{R}^{b \times s \times r}$ pekee unaochukua baiti $8 b s r L$ katika umbizo la biti-16 wakati wa uenezaji nyuma ($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), ikipunguza kilele cha VRAM kwenye LLaMA2-7B kutoka GB 55.6 hadi GB 42.3 (kuokoa hadi mara 1.4). **VeRA** (Kopiczko et al., Oktoba 2023 / ICLR 2024) iligandisha matriki za nasibu za pamoja $A$ na $B$ katika safu zote (zikijengwa upya kutoka mbegu moja) na kuacha vekta mbili tu za skela za ulalo $d$ na $b$ zikifunzwa:

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

ikipunguza idadi ya vigezo kutoka $2 L_{\text{tuned}} d_{\text{model}} r$ hadi $L_{\text{tuned}}(d_{\text{model}} + r)$ na kupunguza faili ya adapta mara 10–100 (hadi mamia ya kilobaiti). **rsLoRA** (Kalajdzievski, Novemba 2023) iliondoa kutoweka kwa mwinuko katika madaraja ya juu ($r \ge 64$) kwa kubadilisha kipengele cha $\alpha / r$ na kizidishi kinachoimarisha daraja $\alpha / \sqrt{r}$:

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

ikiwezesha upanuzi bora wa juu wa uwezo wa adapta.  
Tatizo la upanuzi wa dirisha la muktadha lilishughulikiwa na **LongLoRA** (Chen et al., Septemba 2023 / ICLR 2024). Ili kukwepa ugumu wa kimraba wa mafunzo wa $O(n^2)$, mbinu hii ilianzisha **umakini mchache uliosogezwa ($\text{S}^2\text{-Attn}$)**: vichwa hugawanywa nusu, tokeni katika nusu ya pili husogezwa kwa nusu ya ukubwa wa kikundi, na umakini hukokotolewa ndani ya vikundi (sawa na Swin Transformer), ikihifadhi mtiririko wa taarifa kutoka mwanzo hadi mwisho. Wakati wa ubashiri, modeli hurejea kwenye umakini kamili wa kawaida (inaoana na FlashAttention-2). Kwa umuhimu, waandishi waligundua hitaji la kufungua safu za vipachiko (*embedding*, <2% vigezo) na urekebishaji wa kanuni (*normalization*, ≤0.004%). Katika tokeni 65,536, sehemu ya FLOPs za umakini ilishuka kutoka 72.2% hadi 39.4%, na kwenye nodi moja ya 8×A100 muktadha wa LLaMA2-7B ulipanuliwa hadi tokeni 100,000 (*perplexity* ya PG-19 ya 2.48–2.50 dhidi ya 2.98–3.73 kwa LoRA ya kawaida).  
Katika upatanisho, **DPO** (*Direct Preference Optimization*, Rafailov et al., Mei 2023) ilileta mabadiliko ya mfumo kwa kuondoa modeli ya zawadi pamoja na mzunguko wa PPO. Kutokana na ukuzaji wa zawadi wenye udhibiti wa KL, usemi wa umbo lililofungwa kwa sera bora hufuata:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

Kuingiza hii katika modeli ya Bradley–Terry hufuta chaguo-msingi la mgawanyo $Z(x)$ na kutoa hasara ya moja kwa moja ya uainishaji juu ya jozi $(y_w, y_l)$:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

Kwa mujibu wa marudio yaliyojumuishwa ya kiviwanda, DPO inakaribia ubora wa PPO ndani ya pointi 0.3 kwenye MT-Bench kwa gharama ya ukokotoaji iliyo chini mara 10 hivi.  
Hatimaye, ili kuunganisha modeli na adapta zilizofunzwa kwa uhuru bila mwingiliano wa kelele au migongano ya alama, **TIES-Merging** (Yadav et al., NeurIPS 2023) na **DARE** (Yu et al., 2023) zilianzishwa. Ikifanya kazi kwenye vekta za kazi $\tau_t = \theta_t - \theta_{\text{init}}$, TIES-Merging huendesha hatua tatu: (1) **Trim**—kuweka sufuri vigezo vyenye ukubwa mdogo zaidi huku ikibakiza $k\%$ ya juu (kutoa $\hat{\tau}_t$); (2) **Elect Sign**—kuchagua alama inayotawala kwa jumla ya ukubwa $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$; (3) **Disjoint Merge**—kuchukua wastani wa thamani za $\hat{\tau}_t^p$ zisizo sufuri zinazolingana na alama iliyochaguliwa pekee, kutoa uzito wa mwisho $\theta_m = \theta_{\text{init}} + \lambda \tau_m$. **DARE** (*Drop And REscale*) kwanza hutupa kwa nasibu sehemu $p$ ya uzito wa mabadiliko na kuongeza skela ya mabaki kwa $\frac{1}{1-p}$, ikihifadhi matarajio huku ikipunguza migongano (mseto wa **DARE-TIES** ukawa kiwango cha kawaida katika MergeKit na PEFT).

## **2024: Mgawanyo wa Uzito (DoRA), Uanzishaji wa Spektra (PiSSA/OLoRA), Mwelekeo wa Mwinuko (GaLore), na RL Bila Mkosoaji**

Mwaka 2024, changamoto kuu zikawa kuziba pengo la mienendo ya mafunzo kati ya PEFT na urekebishaji kamili, kuharakisha mlingano kupitia uanzishaji wenye msingi wa kihisabati, kuwezesha uboreshaji wa daraja kamili kwenye GPU za kawaida za watumiaji, na kuondoa modeli nzito za wakosoaji.

### **DoRA: Mgawanyo wa Uzito katika Ukubwa na Mwelekeo (Liu et al., ICML 2024 Oral)**

Katika **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, ICML 2024 Oral—kukubaliwa 1.5%), NVIDIA Research ilifichua chanzo cha msingi cha tofauti kati ya mienendo ya LoRA na urekebishaji kamili. Kwa kugawanya matriki ya uzito $W \in \mathbb{R}^{d \times k}$ kuwa vekta ya ukubwa (*magnitude*) $m \in \mathbb{R}^{1 \times k}$ na kipengele cha mwelekeo (*direction*) $V \in \mathbb{R}^{d \times k}$, walibaini kuwa chini ya urekebishaji kamili, usasishaji wa ukubwa na mwelekeo unaonyesha **uhusiano hasi** (mtandao unaweza kuzungusha mwelekeo kidogo bila kubadilisha sana kanuni), ilhali katika LoRA ya kawaida vinafungwa na **uhusiano chanya**, jambo linaloweka kikomo kwa usahihi wa urekebishaji wa kina.  
DoRA hutenganisha nyuzi hizi mbili za uhuru waziwazi:

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

ambapo $\|\cdot\|_c$ ni kanuni ya vekta ya $L_2$ kwa kila safuwima, $m$ inaanzishwa kuwa $\|W_0\|_c$ na kufunzwa moja kwa moja (ikiongeza ~0.01% tu ya vigezo), na LoRA inashughulikia mabadiliko ya mwelekeo pekee. Ili kuepuka kuelemea kumbukumbu kwa grafu ya nyuma kupitia kanuni ya kigawaji, $C = \|V'\|_c$ hutenganishwa na grafu ya mwinuko (*gradient detachment*) kwa upotevu usio na maana wa usahihi. Baada ya mafunzo, $W'$ hujikunja kuwa matriki moja yenye ucheleweshaji sifuri wa ubashiri.  
Katika vipimo vinane vya kufikiri kwa busara ya kawaida (*commonsense reasoning*), DoRA ilizidi LoRA katika familia nzima ya LLaMA: +3.7 pp kwenye LLaMA-7B (78.4% dhidi ya 74.7%), +1.0 pp kwenye LLaMA-13B (81.5% dhidi ya 80.5%), +2.1 pp kwenye LLaMA2-7B (79.7% dhidi ya 77.6%), na +4.4 pp kwenye LLaMA3-8B (85.2% dhidi ya 80.8%). Faida hiyo inaonekana zaidi katika madaraja ya chini sana: katika $r = 4$ DoRA inahifadhi usahihi wa 61.89% dhidi ya 39.49% kwa LoRA, na katika $r = 8$ inafikia 77.96% dhidi ya 40.74%. Kuunganisha DoRA na ukadiriaji wa biti-4 wa msingi (**QDoRA**) kuliwezesha kuishinda QLoRA kwenye maunzi yenye rasilimali chache.

### **LoRA+: Kutokuwa na Ulinganifu wa Kiwango cha Kujifunza (Hayou et al., ICML 2024)**

Uchambuzi wa LoRA chini ya nadharia ya upana usio na kikomo ($\mu\text{P}$, Tensor Programs; Hayou et al., Februari 2024) ulionyesha kuwa kutokana na maumbo yaliyogeuzwa ya $A \in \mathbb{R}^{r \times n}$ na $B \in \mathbb{R}^{n \times r}$, kiwango kimoja cha kujifunza $\eta_A = \eta_B$ hutoa mienendo duni ya kujifunza sifa katika mitandao mipana. Kudumisha usasishaji wa sifa wa $\Theta(1)$ kadri $n \to \infty$ kunahitaji skela isiyo linganifu:

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

Kwa vitendo, kuchagua kizidishi cha kudumu $\lambda > 1$ (karibu 16 katika mipangilio ya kawaida ya LLM) huharakisha mlingano hadi mara 2 na kuboresha usahihi kwa 1–2% bila gharama yoyote ya ziada ya kumbukumbu au ukokotoaji.

### **Uanzishaji wa Spektra na Misingi Mbadala: PiSSA, OLoRA, EVA, IR-QLoRA, na FourierFT**

Mwaka 2024, makala kadhaa zilionyesha kwa wakati mmoja kuwa kubadilisha uanzishaji wa nasibu wa $(A, B)$ na mgawanyo wa kimuundo wa matriki ya msingi au vichocheo huharakisha mlingano kwa kiasi kikubwa. **PiSSA** (*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024) hufanya SVD ya haraka ya $W = U \Sigma V^\top$, ikiweka vipengele $r$ vya juu vya kipekee katika matriki zinazofunzwa $B$ na $A$ na "mkia" katika baki lililogandishwa $W^{\text{res}}$:

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

Mpango huu hurekebisha mielekeo mikuu ya uzito wa msingi tangu hatua ya kwanza. Katika toleo la biti-4 la **QPiSSA**, ni baki $W^{\text{res}}$ ndilo linalokadiriwa kuwa NF4, na kupunguza kosa la ukadiriaji kwa wastani wa 19–20% (na hadi 49% kwenye mielekeo ya funguo ya LLaMA-3-70B), na kupandisha usahihi wa GSM8K wa LLaMA-3-70B kutoka 81.73% (QLoRA) hadi 86.05%. Mbinu inayofanana nayo **OLoRA** (Büyükakyüz, Juni 2024) inabadilisha SVD kwa ufafanuzi wa haraka wa QR mwembamba $W = QR$ ($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$), ikiboresha hali ya mwinuko kwa gharama ndogo ya uanzishaji wa mara moja.  
Ndani ya urekebishaji unaozingatia ukadiriaji wa mwaka 2024, sambamba na LoftQ na QA-LoRA, **IR-QLoRA** (Qin et al., 2024) ilijitokeza kwa kupunguza upotevu wa taarifa chini ya ukadiriaji wa biti-4 kupitia kuhifadhi entropia na takwimu za usambazaji wa uzito pamoja na adapta za daraja la chini. Uanzishaji unaotegemea data uliendelezwa na **EVA** (Paischer et al., 2024—SVD ya vichocheo vya pembejeo yenye ugawaji wa daraja kwa mtawanyiko ulioelezwa) na **CorDA** (Yang et al., 2024—hali ya urekebishaji wa haraka IPM na hali ya kuhifadhi maarifa KPM). Zaidi ya bidhaa za matriki, **FourierFT** (Gao et al., ICML 2024—kujifunza vigawo vichache vya 2D-DFT, ikiishinda LoRA kwenye LLaMA2-7B kwa vigezo milioni 0.064 badala ya milioni 33.5) na **RED** (*Representation Editing*—skela na usogezaji wa moja kwa moja wa vekta zilizofichika $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$) zilifungua njia zisizo za matriki.

### **GaLore na Q-GaLore: Mafunzo ya Daraja Kamili kupitia Mwelekeo wa Mwinuko (Zhao et al., ICML 2024)**

**GaLore** (*Gradient Low-Rank Projection*, Zhao et al., Machi 2024) ilihamisha makadirio ya daraja la chini kutoka uzito kwenda kwenye *miinuko*, ikionyesha kuwa matriki ya mwinuko $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$) inakuwa ya daraja la chini wakati wa mafunzo. Kila baada ya hatua $T$, kielekezaji cha ulalo $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$ hukokotolewa kupitia SVD ya mwinuko; kisha momenti za Adam $(M_t, V_t)$ huhifadhiwa katika nafasi fupi ya $\mathbb{R}^{r \times n}$, na hatua inayotokana huelekezwa nyuma katika nafasi kamili ya uzito:

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

Kwa kuwa nafasi-ndogo $P_t$ hubadilika mara kwa mara, usasishaji wa jumla kwa $W$ unabaki kuwa wa daraja kamili. Jumla ya kumbukumbu kwa uzito na hali za kiboreshaji ni $(mn + mr + 2nr)$ dhidi ya $(mn + 3mr + 3nr)$ kwa LoRA. Ikichanganywa na Adam ya biti-8 na usasishaji wa uzito wa safu-kwa-safu, **8-bit GaLore** ilipunguza VRAM ya mafunzo ya awali ya LLaMA-7B kwenye C4 kutoka GB 58 hadi GB 22.0 (−63.3% jumla ya kumbukumbu na −82.5% kumbukumbu ya kiboreshaji), ikiwezesha mafunzo ya daraja kamili ya 7B kutoshea kwenye RTX 4090 moja ya mtumiaji (GB 24) kwa *perplexity* ya uthibitishaji ya ~14.6–15 juu ya tokeni 20B. Mrithi wake aliyekadiriwa **Q-GaLore** (mwelekeo wa INT4 na urekebishaji wa daraja kwa kila safu) alifunza LLaMA-7B kuanzia mwanzo kwenye RTX 4060 Ti moja (GB 16).

### **RL Bila Mkosoaji na Upatanisho Bila Modeli Rejea: GRPO, RLOO, ORPO, SimPO, na KTO**

Mwaka 2024, kuondoka kimfumo kutoka mpango ghali wa PPO-RLHF kulijitokeza katika mielekeo miwili. Katika RL ya mtandaoni, **DeepSeekMath** (Shao et al., Februari 2024) ilianzisha **GRPO** (*Group Relative Policy Optimization*), ikiondoa kabisa modeli ya mkosoaji na kuokoa takriban 40% ya kumbukumbu ya GPU. Kwa kila ombi $q$, kikundi cha majibu $G$ $\{o_1, \dots, o_G\}$ chenye zawadi $\{r_1, \dots, r_G\}$ huchukuliwa kama sampuli kutoka sera ya zamani $\pi_{\theta_{\text{old}}}$, na faida (*advantage*) ya kila tokeni katika jibu $o_i$ inafafanuliwa kwa usawazishaji ndani ya kikundi:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

Lengo la GRPO linachanganya mbadala uliokatwa wa PPO na kikadiriaji cha mchepuko wa KL kisicho na upendeleo na kisicho hasi juu ya tokeni zilizochukuliwa sampuli:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

ambapo $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ na $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$. Mbinu inayohusiana **RLOO** (*REINFORCE Leave-One-Out*, Ahmadian et al., 2024) hukadiria faida kupitia msingi wa kuacha-moja-nje juu ya majaribio mengine $G-1$ ya kikundi: $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
Katika upatanisho wa nje ya mtandao, mbinu tatu mpya ziliondoa hitaji la kuhifadhi modeli rejea $\pi_{\text{ref}}$ na kupunguza upendeleo wa urefu wa DPO. **ORPO** (Hong et al., EMNLP 2024) iliunganisha SFT na upatanisho kuwa hasara moja kamili kupitia uwiano wa uwezekano (*odds ratios*) $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Mistral-ORPO-$\beta$ (7B) ilifikia 12.20% kwenye AlpacaEval 2.0 na 7.32 kwenye MT-Bench katika hatua moja. **SimPO** (Meng et al., NeurIPS 2024) ilifafanua zawadi ya ndani kama uwezekano wa logi *uliosawazishwa kwa urefu* wenye ukingo lengwa $\gamma > 0$:

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
Kwenye Gemma-2-9B-it, mzunguko mmoja wa SimPO ulipandisha kiwango cha ushindi kinachodhibitiwa kwa urefu kwenye AlpacaEval 2.0 kutoka 51.1% hadi 74.6% kwa majibu mafupi zaidi. Sambamba na hilo, **KTO** (Ethayarajh et al., 2024) ilirekebisha nadharia ya matarajio ya Kahneman–Tversky kwa mafunzo kwenye ishara za jozi mbili zisizo na jozi ("nzuri" / "mbaya").

### **Uunganishaji wa Ujuzi: LoRA Soups (CAT) na MoE-LoRA**

Ili kushinda "athari ya bembea" (*seesaw effect*) katika mafunzo ya kazi nyingi, uunganishaji wa kimoduli wa adapta ulishika kasi mwaka 2024. **LoRA Soups** (Prabhakar et al., Oktoba 2024) ilianzisha uunganishaji unaojifunzwa kwa kila safu **CAT** ($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$), ambapo vigawo $\alpha_i^{(\ell)}$ hurekebishwa katika mzunguko mmoja kwenye kipande cha urekebishaji (5% ya seti za mafunzo) huku adapta zikiwa zimegandishwa, na kuondoa mwingiliano mtambuka wa $B_i A_j$. Waandishi walibainisha kikwazo: majaribio yalihusu uunganishaji wa jozi wa ujuzi mbili, na katika jaribio la uimara wa miundo mitatu ya maelekezo, uchanganyaji wa kawaida wa data (DATA-MIX) bado ulizidi mbinu za uunganishaji. Katika tawi linalobadilika, **MoELoRA** na **HydraLoRA** (Tian et al., 2024) zilioanisha matriki ya pamoja ya ubanaji $A$ na matriki nyingi maalum za upanuzi $B_i$ zinazobadilishwa na kielekezaji kinachofunzwa.

## **2025: Enzi ya Kufikiri kwa RLVR (DeepSeek-R1, DAPO), "LoRA Bila Majuto," na Mageuzi ya Maelekezo (GEPA)**

Mwaka 2025, mabadiliko yaliimarika kutoka SFT ya kuiga (ambayo zaidi hukariri ruwaza za seti ya mafunzo) kuelekea ujifunzaji wa uimarishaji wenye zawadi zinazothibitishwa (**RLVR**), unaochochea ujumlishaji wa ujuzi wa kufikiri.

### **DeepSeek-R1 na DAPO: Kuimarisha Mafunzo ya RL kwa Kiwango Kikubwa**

Mnamo Januari 2025, kutolewa kwa **DeepSeek-R1** (arXiv:2501.12948) kulionyesha kuwa kutumia GRPO na vithibitishaji vya hakika (kukagua misemo ya kihisabati, majaribio ya vitengo vya msimbo, uthibitishaji rasmi wa muundo) kunapandisha usahihi wa hisabati ya Olimpiki ya AIME kutoka 15.6% hadi 71.0%, kukichochea kujithibitisha na kurekebisha hitimisho za kati.  
Katika marudio huria kwenye Qwen2.5-32B, GRPO ya kawaida ilikwama kwenye dari ya pointi 30 kwenye AIME 2024 dhidi ya 47 kwa DeepSeek-R1-Zero-Qwen-32B. Mnamo Machi 2025, ByteDance Seed na Chuo Kikuu cha Tsinghua walianzisha **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025), wakibainisha visababishi vinne vya kushindwa na kutoa marekebisho sahihi:

> 1. **Ukataji Usio Linganifu (Clip-Higher).** Chini ya $\varepsilon = 0.2$ iliyo linganifu, tokeni yenye uhakika mkubwa ya uwezekano 0.9 inaweza kupanda hadi 1.08 (bila kugusa mpaka wa juu), ilhali tokeni adimu ya utafiti yenye uwezekano 0.01 hukatwa katika 0.012, na kusababisha kuanguka kwa entropia (*entropy collapse*). Kutenganisha mipaka kuwa $\varepsilon_{\text{low}} = 0.2$ na $\varepsilon_{\text{high}} = 0.28$ kunadumisha entropia ya uzalishaji karibu na 0.4 na kuhifadhi utofauti wa utafutaji.  
> 2. **Sampuli Zinazobadilika (Dynamic Sampling).** Iwapo majibu yote $G$ katika kikundi ni sahihi au yote si sahihi, mtawanyiko wa zawadi ni sufuri ($\hat{A}_{i,t} = 0$) na mwinuko hutoweka. DAPO huchukua sampuli mpya za makundi hadi kila kikundi kitimize kutokuwa butu:
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Hasara ya Kiwango cha Tokeni (Token-Level Loss).** Kuchukua wastani wa hasara kwanza ndani ya kila jibu ($\frac{1}{|o_i|}$) na kisha katika kikundi ($\frac{1}{G}$) katika GRPO hupunguza uzito wa tokeni katika minyororo mirefu ya mawazo na kuhimiza urefu usio wa lazima kwenye majibu yasiyo sahihi. DAPO huchukua wastani wa hasara kwa usawa katika tokeni zote za kikundi na huzima adhabu ya KL:
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **Uundaji Laini wa Zawadi ya Urefu Kupita Kiasi (Soft Overlong Reward Shaping).** Kukata ghafla uzalishaji kwenye kikomo $L_{\max}$ kwa zawadi $-1$ huingiza kelele za mwinuko. Eneo la bafa ya mstari $L_{\text{cache}}$ linaanzishwa (katika majaribio $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$):
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

Kuwasha mifumo hii kwa mfululizo kulipandisha alama ya AIME 2024 ya Qwen2.5-32B kutoka pointi 30 hadi 50 (ikizidi pointi 47 za DeepSeek-R1-Zero-Qwen-32B katika nusu ya hatua za mafunzo), ingawa wachambuzi wanabainisha kuwa jaribio asili la uondoaji vipengele lilihusu kipimo kimoja na modeli moja ya msingi bila makadirio ya mtawanyiko katika mbegu tofauti. Hata hivyo, kufikia 2026 `loss_type="dapo"` ilikuwa imekuwa chaguo-msingi katika `GRPOTrainer` ya Hugging Face TRL.

### **"LoRA Bila Majuto" (Schulman & Thinking Machines Lab, Septemba 2025)**

Mwaka 2024, "LoRA Learns Less and Forgets Less" (Biderman et al.) iliandika jinsi LoRA inavyobaki nyuma ya urekebishaji kamili katika hisabati na uandishi wa msimbo (ambapo FFT huchochea mabadiliko ya daraja la juu mara 10–100). Hata hivyo, mnamo Septemba 2025, **"LoRA Without Regret"** ya John Schulman na Thinking Machines Lab ilirekebisha makubaliano hayo kwa enzi ya mafunzo ya baada (*post-training*). Chini ya GRPO kwenye vipimo vya hisabati (MATH, GSM8K), hata **LoRA ya daraja-$r = 1$** ilifikia usawa na urekebishaji kamili. Katika marudio huru (blogu ya Orchestra Research, mwishoni mwa 2025–Januari 2026), LoRA ya daraja-1 ilifikia usahihi wa 56% kufikia hatua ya 50 (ikitulia karibu na 52%) kwa ufuataji wa muundo wa 100%, ilhali urekebishaji kamili ulianguka hadi 0% katika kiwango cha juu cha kujifunza na kushuka kutoka kilele cha 43.8% hadi 33.3% katika kiwango cha chini cha kujifunza. Kanuni kuu ya kiutendaji ilikuwa kuhama kutoka kurekebisha safu za umakini pekee kwenda **safu zote za mstari** (`target_modules="all-linear"`, ikiwemo MLP) kwa kiwango cha juu zaidi cha kujifunza. Kwa mujibu wa tafiti za kihandisi za NVIDIA NeMo, mnamo Desemba 2025 timu ya Mind Lab ilipanua GRPO kwa LoRA hadi modeli ya vigezo 1T kwenye GPU 64 za H800.

### **Adapta za Daraja la Juu, Usanifu-Pamoja wa Mifumo, na Mageuzi ya Maelekezo (GEPA)**

Mielekeo mingine mitatu ya kiteknolojia ilijengeka mwaka 2025. Kwanza, mbinu za kushinda dari ya daraja la chini bila kuvimbisha vigezo: **HiRA** (Huang et al., ICLR 2025) ilitumia bidhaa ya kipengele-kwa-kipengele ya Hadamard kuzalisha usasishaji wa daraja la juu, ikifikia 81.42% kwenye LLaMA2-7B dhidi ya 79.69% kwa DoRA na 77.61% kwa LoRA; **RoRA** (2025) iliimarisha miinuko hadi daraja $r = 128$, ikipandisha LLaMA3-8B hadi 87.3% na kuishinda LoRA kwa +5.7 pp kwenye Sheared-LLaMA-1.3B iliyopunguzwa; **ElaLoRA** (Chang et al., 2025) iliunganisha upunguzaji na upanuzi unaobadilika wa daraja; na **LoRAM** (NeurIPS 2025 Spotlight) ilibadilisha SVD ya gharama kubwa katika PiSSA kwa misingi ya hakika ya mageuzi ya saini (*discrete sine transform*, DST).  
Pili, uboreshaji wa mifumo na kialgoriti: **LoRAFusion** (Septemba 2025) iliboresha usambamba wa bomba (*pipeline parallelism*) na muunganisho wa viini (*kernel fusion*) kwa LoRA; **QRPO** (NeurIPS 2025) iligeuza mafunzo kwenye zawadi halisi kuwa urejeshaji wa nje ya mtandao wenye chaguo-msingi la mgawanyo la kianalitiki $Z_q(x) = \beta(\exp(1/\beta) - 1)$; na **LoRA on the Go (LoGo)** (Novemba 2025) iliwezesha uchaguzi unaobadilika wa $\text{top-}k$ wa adapta bila mafunzo papo hapo kupitia kanuni za vichocheo na entropia. Tatu, mafanikio makubwa katika urekebishaji usio wa kiparameta: **GEPA** (*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026) iliunganisha tafakari ya lugha asilia juu ya kumbukumbu za makosa na uchaguzi wa Pareto wa wagombea na kuishinda GRPO kwa 6–19 pp (hadi 20%) huku ikitumia majaribio machache hadi mara 35 kwenye kazi za hatua nyingi (HotpotQA, HoVer, PUPA).

## **2026–2027: FP4 Asilia (NVFP4/MXFP4), Usanifu-Pamoja wa Kache ya KV, Uchujaji wa Kiuchumi, na Urekebishaji wa Ndani**

Kufikia mwishoni mwa 2026 kuelekea 2027, urekebishaji maalum ulikuwa umekomaa kuwa safu wima ya maunzi–programu ambapo miundo ya nambari, viini vya umakini, usimamizi wa kache ya KV, na uundaji wa maelekezo vinabuniwa kwa pamoja.

### **Umbizo Asilia la Biti-4: NVFP4 dhidi ya MXFP4 na QAT/QAD Inayolingana na Utekelezaji**

Mabadiliko makuu ya maunzi ya 2025–2027 yalikuwa kubadilisha ufunguaji wa kiprogramu wa QLoRA (NF4 → BF16) kwa **ukokotoaji asilia wa W4A4** kwenye NVIDIA Blackwell (B200/B300), NVIDIA Rubin (vipimo vya mtengenezaji vinataja hadi 35 PFLOPS mafunzo na 50 PFLOPS ubashiri katika NVFP4, GB 288 za HBM4 zenye kipimo data kinachodaiwa kufikia TB/s 22 na makadirio ya sekta ya ~TB/s 20 kwa makundi ya awali; usafirishaji kwa watoa huduma wakubwa ukianza nusu ya pili ya 2026, ukodishaji mpana wa wingu mwaka 2027), na AMD Instinct MI355X / MI455X (GB 432 za HBM4).  
Miundo yote miwili ya sekta husimba vipengele binafsi katika biti-4 E2M1 (biti 1 ya alama, biti 2 za kipeo, biti 1 ya mantisa—viwango 16 haswa $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$), ikitofautiana katika ukubwa wa vizuizi vya skela:

> * **NVFP4 (NVIDIA):** mpango wa ngazi mbili—skela moja ya biti-8 E4M3 kwa kila uzito 16 pamoja na skela ya kimataifa ya FP32: $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$, ikitoa 4 + 8/16 = 4.50 biti halisi kwa kila uzito. Kwa vipimo vya mtengenezaji (NVIDIA Transformer Engine kwenye B300, maumbo ya modeli ya 5B), NVFP4 huharakisha hatua kamili ya mafunzo mara 2.03 dhidi ya BF16 (na uzidishaji halisi wa GEMM mara 3.55).  
> * **MXFP4 (Open Compute Project / AMD / OpenAI):** skela ya ngazi moja ya nguvu ya mbili E8M0 ($\hat{W}_i = 2^{p_b} \cdot C_i$) kwa kila kizuizi cha uzito 32—4 + 8/32 = 4.25 biti/uzito. MXFP4 ndilo umbizo linalotumika kukadiria wataalamu katika modeli huria ya MoE ya OpenAI gpt-oss-120b (jumla 117B, hai 5.1B) ili itoshee katika GB 80 za VRAM. Katika uwasilishaji wa AMD wa MLPerf Training v6.1 (MI355X, kanuni ya ALTO na viini vya FlyDSL), uzito wa msingi uliogandishwa hukadiriwa kuwa MXFP4 mara moja wakati wa kupakia, ilhali tawi la LoRA huendeshwa moja kwa moja ndani ya **mwisho wa kiini cha GEMM (*GEMM kernel epilogue*)**, ikiondoa uandishi wa kati wa HBM na kuharakisha mafunzo ya Llama 3.1 8B mara 1.19 (kutoka dakika 86.84 hadi 72.94).

Ili kuziba kushuka kwa usahihi wakati wa kupeleka uzito na vichocheo vya biti-4, **QAT/QAD/QARL Inayolingana na Utekelezaji** iliibuka mwaka 2026 (mfumo wa **QATFactory**, 2026). Kuiga hesabu lengwa za NVFP4/MXFP4/`Q4_K` kunawezesha unyonyaji maarifa unaozingatia ukadiriaji (*quantization-aware distillation*, QAD) na RL (QARL) hata kwenye H100 zisizo na viini asilia vya tensa vya FP4, kwa usafirishaji wa moja kwa moja kwenda vLLM, SGLang, na llama.cpp. Kwenye Qwen3.5-9B, QAD ilipandisha usahihi wa wastani kutoka 65.4% (PTQ bora zaidi) hadi 68.9% chini ya NVFP4 na kutoka 56.4% hadi 66.0% chini ya MXFP4, huku NVFP4 QARL ikitoa +2.7 pp usahihi na kuongeza kasi mara 1.23 dhidi ya BF16 RL ikifuatiwa na PTQ (ingawa waandishi walibainisha kuwa LoRA ya daraja-16, licha ya kupunguza kumbukumbu mara 2.9, haizibi kabisa pengo na QAD ya vigezo kamili). Kwa kupunguza kosa la ukadiriaji, **FlipQuant** (2026) iliziba 42.5% ya pengo la *perplexity* kati ya NVFP4 na BF16 dhidi ya 13.3% kwa FourOverSix.

### **Wimbi Jipya la PEFT Yenye Uwezo Mkubwa wa Kujieleza na Mjadala wa Kisayansi wa 2026**

Utafiti wa 2026 ulichunguza upya kikamilifu kizuizi chenyewe cha daraja la chini. **WaveFT** na **SHiRA** (ICLR 2026) hufunza seti chache ya kuratibu $p$ za nasibu katika kikoa cha mawimbi madogo (*wavelet domain*) cha usasishaji ($\Delta W = \mathcal{W}^{-1}(C)$), zikitegemea lema iliyothibitishwa ya kiusawazishaji: matriki ya nasibu chache ya $n \times n$ yenye maingizo $p = n(\ln n + c_n)$ yasiyo sufuri kadri $c_n \to \infty$ ina **daraja kamili** kwa uwezekano unaoelekea 1, ikiwa na ucheleweshaji sifuri wa ubashiri baada ya kujumlisha. **LR-LoRA** (2026) hutumia kutokuwa na mstari kunakojifunzwa $\phi(BA)$ juu ya msingi wa *shifted-sinc* moja kwa moja kwenye bidhaa $BA$ (ikiongeza mzigo wa 0.5–1.0% tu kwa kila hatua na 0% wakati wa ubashiri baada ya kuunganishwa), ikifikia 88.22% kwenye LLaMA3-8B (170k) dhidi ya 87.05% kwa ElaLoRA, 85.88% kwa AdaLoRA, na 85.24% kwa LoRA. Utafiti wa *Findings of EMNLP 2026* (Ploner & Akbik) uliunganisha mbinu za daraja linalobadilika katika madarasa manne (ukuaji, upunguzaji, ugawaji upya, ugawaji awali), huku **GDPO** (Januari 2026) ikianzisha usawazishaji uliotenganishwa wa zawadi za aina tofauti kwa RL thabiti ya malengo mengi.  
Kipimo muhimu cha kusawazisha mbio hizi za ugumu kilikuwa ukosoaji wa Mei 2026 **"Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning."** Waandishi wake walionyesha unyeti mkubwa mno wa LoRA kwa kiwango cha kujifunza, wakionyesha kuwa kwa urekebishaji makini wa vigezo-kuu, LoRA ya kawaida inalingana au inazidi matoleo mengi mapya; mapitio ya IJSRT (2026) vivyo hivyo yalibainisha kuwa usanifishaji wa vipimo linganishi unabaki nyuma ya kasi ya machapisho. Hitimisho makini la kiutendaji kwa 2027 ni kali: LoRA/DoRA ya safu zote za mstari iliyorekebishwa vizuri inabaki kuwa msingi, na matoleo maalum huletwa tu baada ya kuthibitisha kijaribio kikwazo cha uthibitishaji.

### **Muktadha Mrefu Sana, Usanifu-Pamoja wa Kache ya KV, na Uchujaji wa Kiuchumi (2026–2027)**

Katika miktadha ya tokeni 100K–1M, kumbukumbu ya vichocheo na kache ya KV zikawa vikwazo vinavyotawala. Kwa mujibu wa ripoti za kiviwanda, toleo la Machi 2026 la Unsloth lenye FP8 RL liliwezesha GRPO kwenye Qwen3-8B katika muktadha wa 110K kwenye H100 moja (GB 80) na QLoRA kwenye gpt-oss hadi tokeni 380K kwenye B200 moja (GB 192). Katika makutano ya PEFT na ubanaji wa kache ya KV (KVzip, ChunkKV, DynSplit-KV), miundo mseto iliibuka: **PatchKV** (2026) hufidia upotevu wa ubanaji mkali wa kache ya KV kupitia kiraka cha kimuktadha cha kianalitiki kwenye uzito wa MLP wakati wa *prefill* (ikithibitishwa hadi tokeni 170K kwenye SCBench); **Multi-LoRA Shared-A KV Caching** (2026) huruhusu mifumo ya mawakala wengi yenye adapta tofauti kushiriki kache moja ya KV kupitia matriki ya pamoja ya ubanaji $A$; na injini kama SGLang (ramani ya Q1 2026) na FastLibra ziliunganisha ubadilishaji wa adapta za LoRA (ikiwemo safu za MoE) na usimamizi wa vizuizi vya kache ya KV.  
Sambamba na hilo, matumizi ya PEFT yalipitia uchujaji mkali wa kiuchumi. Sekta kwa kiasi kikubwa iliachana na kuingiza ukweli mpya ndani ya uzito kupitia LoRA na badala yake kupendelea RAG na zana za mawakala (katika jaribio la mabadiliko 48 ya ukweli pinzani, RAG yenye fahirisi ya papo hapo ilifikia usahihi wa 95.8% na wakala anayetumia zana alifikia 91.7%). Hata hivyo, seti mbili huru za data za 2026 zinachora mpaka sahihi kati ya mageuzi ya maelekezo na urekebishaji wa uzito:

> * **Kwenye kazi finyu zenye modeli ndogo (Qwen3 0.6B–4B):** kipimo kilichodhibitiwa cha kazi 17 (OpenReview, 2026) kilionyesha kuwa ujifunzaji ndani ya muktadha (ICL) hufikia ukomo katika mifano 25–50, ilhali zaidi ya ~mifano 50 yenye lebo LoRA iliyounganishwa inazidi ICL na GEPA (bila mnyororo wa mawazo) katika usahihi na jumla ya gharama ya umiliki ($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$), ikipata hadi +66.6 pp kwenye uhariri wa maandishi na ufichaji wa taarifa binafsi (PII). Vivyo hivyo, utafiti wa kiviwanda wa Highlighter.ai (2025) kwenye viainishaji vilivyofungwa ulionyesha Qwen2.5-7B iliyorekebishwa ikifikia usahihi wa 88% dhidi ya 31% kwa modeli ya juu iliyopewa maelekezo pekee.  
> * **Kwenye kazi za mawakala za hatua nyingi na trafiki ya wastani:** makadirio ya sekta (LLM-Stats, 2026) yanaonyesha kuwa uhifadhi wa kache ya kiambishi awali (*prefix caching*) wa watoa huduma ulihamisha kizingiti cha faida cha urekebishaji maalum kutoka maombi 10,000 hadi 50,000–100,000/siku. Matokeo yake, kiwango cha 2026–2027 kikawa msururu mseto wa **BetterTogether**: saini ya kutangaza ya DSPy → mageuzi ya maelekezo ya GEPA/MIPROv2 (au tafakari ya mstari NPO) → *prefix caching* → unyonyaji maarifa/SFT kwenda modeli fupi (3B–14B) → RLVR (GRPO/DAPO) → uboreshaji upya wa maelekezo juu ya uzito uliosasishwa (+2–5 pp, huku **MetaTuner 2026** ya pamoja ya kipande-kipande na endelevu ikiishinda BetterTogether ya hatua kwa 10–17% nyingine). Tafiti za NVIDIA NeMo zinathibitisha uchumi huu: CodeRabbit (Agosti 2026) ilifunza kielekezaji cha ukaguzi wa msimbo kupitia LoRA SFT ya daraja-8 + GRPO ndani ya chini ya saa 3 na \$100 (ikiongeza makubaliano kutoka 75.8% hadi 80.7% kwa nusu ya gharama ya ubashiri), na Atlassian (Novemba 2026) ilirekebisha Nemotron 3 Nano 4B (SFT+DPO kwa saa 5 kwenye 1×H200), ikipandisha F1 ya udhibiti kutoka 0.66 hadi 0.81 na kupunguza ucheleweshaji kutoka ms 740 hadi 350.

### **PEFT Kwenye Kifaa (On-Device) na Shirikishi (Federated)**

Kuongezeka kwa kasi kwa bei za rejareja za GPU za kujitegemea za watumiaji mwaka 2026 (kwa mujibu wa mapitio ya maunzi ya Oktoba 2026, RTX 5090 yenye bei elekezi ya \$1,999 iliuzwa Marekani kuanzia \$4,300) kuliharakisha kuhama kwa urekebishaji wa ndani kwenda kwenye mifumo ya **kumbukumbu ya pamoja** (*unified memory*): Apple Mac Studio kwenye M5 Ultra (hadi GB 512 kwa TB/s 1.2), NVIDIA DGX Spark, na kompyuta ndogo za Ryzen AI Max+ 395 (GB 128 kwa GB/s 273 na 256 mtawalia). **Apple MLX** (`mlx_lm.lora`) inasaidia kiasili LoRA, DoRA, na QLoRA ya kiotomatiki kwenye nakala za biti-4, ikiruhusu adapta binafsi kufunzwa ndani ya kifaa bila kutuma data kwenye mawingu ya nje. Katika mazingira yaliyosambazwa na ya kliniki, mwelekeo huu unakamilishwa na itifaki shirikishi za PEFT—**Per-FedLoRA** (utenganishaji wa kihierarkia wa uwakilishi chini ya utofauti wa kazi) na **FedMed-LoRA** (matawi pacha ya LoRA kwa urekebishaji wa kitabibu unaolinda faragha).

## **Kiambatisho A: Majedwali ya Muhtasari wa Vipimo Linganishi**

Hapa chini kuna takwimu zilizothibitishwa za kijaribio zilizokusanywa kutoka machapisho ya msingi ya kisayansi na ulinganisho uliorudiwa (2021–2026). Kistari ("—") kinaonyesha kuwa kipimo hicho hakikuwepo katika itifaki ya jedwali asili.

### **Jedwali A1. Uelewa wa Lugha Asilia (GLUE): DeBERTaV3-base na RoBERTa-base**

*Vyanzo: itifaki za AdaLoRA / IncreLoRA / PRILoRA / PiSSA kwenye DeBERTaV3-base (wastani wa majaribio 3–5); ulinganisho wa GaLore dhidi ya LoRA kwenye RoBERTa-base. CoLA inaripoti uhusiano wa Matthews, STS-B inaripoti uhusiano wa Pearson/Spearman, na kazi nyingine zote zinaripoti usahihi (%).*

| Modeli ya Msingi | Mbinu | Vigezo / Kumbukumbu | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | Wastani |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Full Fine-Tuning | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | inayolingana | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | Full Fine-Tuning | 747M (kumbukumbu) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (kumbukumbu) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (kumbukumbu) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (kumbukumbu) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (kumbukumbu) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **Jedwali A2. Kiwango cha GPT-3 175B, QLoRA (biti-4), na Ukadiriaji Mkali wa Biti-2 (LoftQ)**

*Vyanzo: GPT-3 175B; QLoRA 5-shot MMLU (wastani katika LLaMA 7B–65B kwenye Alpaca na FLAN v2); biti-2 NF2 LoftQ dhidi ya QLoRA kwenye DeBERTaV3-base.*

| Jaribio na Modeli | Mbinu | Vigezo Vinavyofunzwa / Upana wa Biti | Kipimo Kikuu 1 | Kipimo Kikuu 2 | Kipimo Kikuu 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Full Fine-Tuning | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +ucheleweshaji wa ubashiri |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB (nakala ya 35 MB)** |
| **LLaMA 7B–65B** (wastani MMLU) | LoRA (msingi BF16) | msingi wa biti-16 | 5-shot MMLU: 53.0% | 65B VRAM: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (wastani MMLU) | QLoRA (msingi FP4) | biti-4 FP4 | 5-shot MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (wastani MMLU) | **QLoRA (NF4 + DQ)** | **biti 4.127/uzito** | **5-shot MMLU: 53.1%** | **65B VRAM: <48 GB** | **Guanaco 65B: 99.3% ChatGPT** |
| **DeBERTaV3-base** (biti-2 NF2) | Full Fine-Tuning | biti-16 (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (biti-2 NF2) | QLoRA ($r = 16 / r = 32$) | biti-2 NF2 | MNLI-m: 76.5 / 79.9 | CoLA: haikutani (N.A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (biti-2 NF2) | **LoftQ ($r = 16 / r = 32$)** | **biti-2 NF2 + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **Jedwali A3. Kipimo cha Kufikiri kwa Busara ya Kawaida (Seti 8 za Data) kwenye Familia ya LLaMA**

*Vyanzo: itifaki moja ya 170K Commonsense Reasoning kutoka DoRA, RoRA, na ulinganisho mpana wa LLaMA2-7B kutoka SeMi-LoRA (IJCAI 2026).*

| Modeli | Mbinu | Vigezo | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Wastani |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (rejea) | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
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

### **Jedwali A4. Vipimo Linganishi vya 2024–2026: Hisabati (GSM8K / AIME 2024), Adapta Zisizo za Mstari (LR-LoRA), na Biti-4 Asilia (NVFP4 / MXFP4)**

*Vyanzo: PiSSA / QPiSSA; LR-LoRA; DAPO; QATFactory (NVFP4 / MXFP4).*

| Kategoria na Modeli | Mbinu Zilizolinganishwa | Matokeo Makuu (Usahihi, %) |
| :---- | :---- | :---- |
| **Hisabati GSM8K (LLaMA-3-70B, biti-4)** | QLoRA dhidi ya **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%** (+4.32 pp, −20% kosa la ukadiriaji) |
| **Hisabati GSM8K (Gemma-7B, BF16)** | LoRA dhidi ya **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%** (+3.25 pp) |
| **Hisabati GSM8K (LLaMA-2-7B, ulinganisho wa biti-4 PiSSA)** | QLoRA dhidi ya LoftQ dhidi ya **PiSSA** | QLoRA: **39.80%**, LoftQ: **40.71%**, PiSSA: **49.13%** |
| **Hisabati ya Olimpiki AIME 2024 (Qwen2.5-32B)** | GRPO ya kawaida dhidi ya **DAPO** dhidi ya R1-Zero | GRPO: **30%**, +Filter: **36%**, +Clip-Higher: **38%**, +SoftLen: **41%**, +TokenLoss: **42%**, **DAPO Kamili: 50%** (rejea DeepSeek-R1-Zero: **47%**) |
| **Kujifunza Daraja (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**, LoRA: **83.09 / 85.24**, AdaLoRA: **83.50 / 85.88**, ElaLoRA: **84.55 / 87.05**, **LR-LoRA: 85.99 / 88.22** |
| **Kujifunza Daraja (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**, LoRA: **80.34 / 84.96**, AdaLoRA: **81.45 / 85.35**, ElaLoRA: **82.55 / 86.20**, **LR-LoRA: 83.90 / 87.30** |
| **Biti-4 Asilia NVFP4 (Qwen3.5-9B, wastani wa vipimo)** | PTQ Bora Zaidi dhidi ya **QAD (QATFactory)** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%** (+3.5 pp) |
| **Biti-4 Asilia MXFP4 (Qwen3.5-9B, wastani wa vipimo)** | PTQ Bora Zaidi dhidi ya **QAD (QATFactory)** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%** (+9.6 pp) |

### **Jedwali A5. Matumizi ya Kumbukumbu (VRAM) na Ufanisi wa Ukokotoaji**

*Vyanzo: ukokotoaji tuli wa VRAM (uzito + miinuko + hali za AdamW za usahihi mchanganyiko); LLaMA-7B GaLore; LongLoRA; kipimo cha mtengenezaji cha NVIDIA Transformer Engine kwenye B300; uwasilishaji wa AMD MLPerf Training v6.1 (MI355X).*

| Mpangilio na Ukubwa | Mbinu | Kumbukumbu (VRAM) | Kasi / Kuongeza Kasi | Maelezo |
| :---- | :---- | :---- | :---- | :---- |
| **Modeli ya 7B** (kumbukumbu tuli, bila vichocheo) | Full FT / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | Pamoja na vichocheo, QLoRA 8B inatoshea katika 10–12 GB (RTX 3090/4090) |
| **Modeli ya 70B** (kumbukumbu tuli, bila vichocheo) | Full FT / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | Inatoshea kwenye 1× A100/H100 80 GB au 1× 48 GB (65B) |
| **Mafunzo ya awali ya LLaMA-7B C4** (kundi la tokeni 256) | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58.0 / 46.5 / 22.0 GB** | Daraja kamili kwenye 1× RTX 4090 | −63.3% jumla ya VRAM na −82.5% hali za kiboreshaji |
| **Muktadha mrefu wa LLaMA2-7B** (tokeni 32K–65K) | LoRA ya kawaida / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25.6–69.8 GB (dhidi ya FFT OOM) | Muda: saa 5.2–52.4 (dhidi ya 39.8–92.5) | Sehemu ya FLOPs za umakini katika 65K inashuka kutoka 72.2% hadi 39.4% |
| **NVIDIA B300 (5B GEMM)**, Transformer Engine | BF16 / FP8 (iliyoahirishwa) / **NVFP4** | biti 4.50/uzito (NVFP4) | **1.00× / 1.61× / 2.03×** (hatua) | GEMM halisi ya NVFP4 inafikia **3.55×** (data ya mtengenezaji) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | msingi v6.0 / **MXFP4 + mwisho wa FlyDSL LoRA** | biti 4.25/uzito (MXFP4) | **dakika 86.84 → 72.94 (1.19×)** | Uzito uliogandishwa hukadiriwa mara moja; adapta huunganishwa ndani ya GEMM |

```mermaid
flowchart LR
    W1["Wimbi la 1 (2018–2022): Ubanaji wa Vigezo na RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["Wimbi la 2 (2023–2024): Kizuizi cha VRAM, Spektra na DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["Wimbi la 3 (2025–2027): RLVR, FP4 Asilia na Usanifu-Pamoja — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```

## **Kiambatisho B: Orodha za Python za Itifaki za Urekebishaji Maalum**

Hapa chini kuna utekelezaji unaoweza kurudiwa wa itifaki kuu za kialgoriti, kuanzia hisabati halisi ya matriki katika PyTorch hadi safu ya uzalishaji ya 2025–2026 (Hugging Face PEFT, TRL, DSPy, na Apple MLX).

### **Orodha B1. Kiini cha Kihisabati cha LoRA, rsLoRA, PiSSA, OLoRA, DoRA, na AdaLoRA katika PyTorch**

Moduli hii inarudia milinganyo mikuu kutoka sura za 2021–2024, ikiwemo utenganishaji wa mwinuko wa kanuni wa DoRA (`detach()`), uanzishaji wa spektra wa PiSSA / QR wa OLoRA, na udhibiti wa ulalo wa AdaLoRA.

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

### **Orodha B2. Itifaki ya Uzalishaji kwa QDoRA / rsLoRA / LoRA+ na AdaLoRA katika Hugging Face PEFT**

Utekelezaji wa kiwango cha sasa (`all-linear` + biti-4 NF4 yenye ukadiriaji mara mbili + DoRA/rsLoRA + kiboreshaji kisicho linganifu cha LoRA+, pamoja na mpangilio wa AdaLoRA wenye mwito unaohitajika wa `update_and_allocate`).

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

### **Orodha B3. Itifaki ya Mwelekeo wa Mwinuko wa Daraja la Chini ya GaLore (PyTorch)**

Utekelezaji wa kila safu wa algoriti ya GaLore: usasishaji wa mara kwa mara wa kielekezaji cha ulalo $P_t$ kupitia SVD ya mwinuko na usasishaji wa momenti za Adam $(M_t, V_t)$ katika nafasi iliyobanwa $\mathbb{R}^{r \times n}$.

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

### **Orodha B4. Urekebishaji wa Kufikiri wa RLVR kupitia GRPO / DAPO kwa LoRA (Hugging Face TRL)**

Itifaki ya sasa ya mafunzo ya baada ya 2025–2026: RL bila mkosoaji juu ya zawadi zinazothibitishwa kwa hasara ya kiwango cha tokeni `dapo`, ukataji usio linganifu wa Clip-Higher, na adapta za daraja la chini katika safu zote za mstari.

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

### **Orodha B5. Uunganishaji wa Adapta: Itifaki ya DARE + TIES-Merging (PyTorch + PEFT)**

Utekelezaji wa algoriti ya hatua tatu ya utatuzi wa migongano ya alama (Trim → Elect Sign → Disjoint Merge) pamoja na utupaji wa nasibu wa DARE na mfano wa mwito wa uzalishaji kwa `add_weighted_adapter`.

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

### **Orodha B6. Safu Mseto ya 2026–2027: Mageuzi ya Maelekezo (`dspy.GEPA`) na Urekebishaji wa Ndani (`mlx_lm.lora`)**

Itifaki ya mwisho inaakisi kiwango cha mizunguko miwili cha 2026–2027: kwanza uundaji usio wa kiparameta wa maelekezo kwa tafakari ya Pareto, na wakati urekebishaji wa ndani wenye faragha unahitajika, kuendesha DoRA ya biti-4 kwenye Apple Silicon (MLX).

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

## **Kiambatisho C: Jedwali la Usaidizi wa Mbinu za Urekebishaji Maalum katika `basalt`**

Kiambatisho hiki kinaoanisha mifumo na itifaki za urekebishaji maalum zilizojadiliwa katika monografia hii (2018–2027) na hali ya `basalt` (`main`, `v0.14.0+`) kufikia 3 Desemba 2026. Hadhi "**inaungwa mkono**" hutolewa tu iwapo utaratibu unafikiwa kupitia amri iliyosajiliwa ya CLI, bendera, njia ya REST, lengo la `QuantizationTarget`, au zana ya MCP yenye uzito halisi; miundombinu ya ndani ambayo haijaunganishwa na CLI/wafunzaji, usaidizi wa sehemu, au bendera za majaribio zilizoahirishwa vinawekwa alama "**sehemu**".

Orodha ya ukaguzi ya safumlalo hizi kwa kitabu cha matatizo cha monografia ya pili inafuatiliwa katika suala [#1075](https://github.com/goodmai/basalt/issues/1075) (sambamba na kitabu cha matatizo cha monografia ya kwanza [#816](https://github.com/goodmai/basalt/issues/816)).

### 1. Uhamisho wa Kawaida, Mbinu za Uchaguzi, na Urekebishaji Upya wa PEFT (2018–2026)

| Mbinu / utaratibu | Sura (mwaka) | Hadhi katika `basalt` | Mahali katika `basalt` (alama, faili, suala) |
|---|---|---|---|
| ULMFiT (LR ya kutofautisha, STLR, ufunguaji wa hatua kwa hatua) | 2018 | bado | Wafunzaji wa `basalt` hufunza adapta za PEFT au safumlalo chache za msamiati badala ya modeli kamili yenye ratiba ya safu-kwa-safu. |
| Adapta za nyongeza (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | bado | Adapta za kizuizi za mfululizo na sambamba hazijatekelezwa (adapta zisizo na ucheleweshaji wa ubashiri zinatumika badala yake). |
| Urekebishaji wa uchaguzi na uchache (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | sehemu | Urekebishaji mchache wa safumlalo binafsi za vipachiko na `lm_head` umetekelezwa ([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)); vinyago vya Diff Pruning / FishMask na mawimbi madogo ya WaveFT havipo. |
| Prefix-Tuning, Prompt Tuning, P-Tuning, na (IA)³ | 2021–2022 | bado | Viambishi awali endelevu vinavyofunzwa na vekta za skela ya vichocheo $l_k, l_v, l_{\text{ff}}$ havijatekelezwa. |
| LoRA na rsLoRA (+ kanuni ya *"LoRA Without Regret"*) | 2021, 2023, 2025; B1, B2 | inaungwa mkono | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` na `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), MCP `train_experts` / `adapter_apply`, uingizaji wa PEFT kwa `use_rslora` ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)), na uunganishaji wakati wa ubadilishaji ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (mgawanyo wa ukubwa na mwelekeo) | 2024; B1, B2, B6 | inaungwa mkono | Usawa kamili wa mafunzo, utoaji huduma, na ubadilishaji/uunganishaji (`--adapter-method dora`, FP32 `DoRALinear` / `QDoRALinear` yenye sakafu ya `1e-8`, kanuni ya kialjebra bila ufunguaji, uhifadhi wa `globalScale` ya NVFP4, na `restorable(_:)` katika [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (utatu wa SVD na bajeti ya daraja inayobadilika) | 2023; B1, B2 | inaungwa mkono | Ratiba kamili ya mafunzo ya AdaLoRA (umuhimu uliolainishwa na kutokuwa na uhakika $\bar{I}^{(t)} \cdot U^{(t)}$ kulingana na Zhang et al., skela ya daraja hai $s \cdot r_{\text{init}} / r_{\text{active}}$, `orthRegWeight` inayoweza kurekebishwa, `tinit`/`tfinal`/`deltaT`) iliyounganishwa kwa wafunzaji wote ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)), pamoja na uingizaji wa PEFT `ADALORA` (`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) katika [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) na [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) na OFT (urekebishaji wa ulalo) | 2021–2024 | inaungwa mkono | Inaungwa mkono kikamilifu kupitia `--adapter-method phm \| oft` ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| Uanzishaji wa spektra na QR (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025; B1 | inaungwa mkono | SVD ya nasibu (`pissa`, `--svd-niter`), QR ya ulalo (`olora`), SVD ya vichocheo + ugawaji upya wa daraja (`eva`, `--eva-samples`, `--eva-redistribute-ranks`), CorDA inayozingatia muktadha (`corda-ipm`, `corda-kpm` yenye Woodbury ya daraja la chini kwa $d_{\text{in}} > 4096$ na `--corda-protected-prompts`), na DST-II (`loram`, `--loram-energy-select`) kwa LoRA na DoRA kupitia `--adapter-init` na `--spectral-export compensated \| svd-compressed \| residual-base` ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)); `--assume-residual-base` na `quant_aligned_init` zinaungwa mkono wakati wa kutoa huduma na `basalt models convert`. |
| Misingi mbadala ya daraja la chini na isiyo ya mstari (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | bado | Misingi ya nasibu iliyogandishwa (VeRA), 2D-DFT (FourierFT), bidhaa za Hadamard (HiRA), na LR-LoRA isiyo ya mstari hazijatekelezwa. |
| LoRA+ (hatua isiyo linganifu $\eta_B = \lambda \eta_A$) | 2024; B2 | inaungwa mkono | Imeunganishwa kikamilifu katika CLI/MCP/Compose v2 (`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)), ikiwa na uhifadhi/uendelezaji kamili wa nakala katika AdamW, Muon, MuonClip, na SOAP katika [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) na walinzi wa [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore na Q-GaLore (mwelekeo wa daraja la chini wa mwinuko) | 2024; B3 | bado | Mwelekeo wa mwinuko wa SVD $P_t^\top G_t$ na momenti zilizobanwa za Adam kwa mtindo wa Orodha B3 hazijatekelezwa. |
| Viboreshaji vya matriki ya adapta: Muon, MuonClip, na SOAP | 2024–2025 | inaungwa mkono | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. Urekebishaji Unaozingatia Ukadiriaji wa Vipimo, FP4 Asilia, na Ukaguzi wa Ubora (2023–2026)

| Mbinu / utaratibu | Sura (mwaka) | Hadhi katika `basalt` | Mahali katika `basalt` (alama, faili, suala) |
|---|---|---|---|
| QLoRA / NF4 (adapta juu ya msingi uliokadiriwa na 4-bit NormalFloat) | 2023; B2 | inaungwa mkono | Adapta hufunzwa na kuendeshwa juu ya misingi ya biti-4, `mxfp4`, na `nvfp4` ([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), viini asilia vya `nf4:32\|64\|128` ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits` (`QuantizedLRPolicy`); uunganishaji wa adapta hupitia usimbuzi mzito ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | inaungwa mkono | Uanzishaji wa baki wa mtiririko kupitia `--quant-recipe loftq \| qpissa \| ir-qlora` na `--adapter-init loftq \| qpissa \| ir-qlora` ([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), uunganishaji wa QA-LoRA wa kikundi bila ufunguaji (`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IRC katika IR-QLoRA ([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)), na upakiaji wa adapta ya baki kupitia `--initial-adapter` na `quant_aligned_init` katika [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (uboreshaji wa baada ya ukadiriaji wa misimbo na skela) | 2024 | inaungwa mkono | `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` katika [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift), na [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (mageuzi ya Hadamard ya kizuizi + Flip-Refinement) | 2025–2026 | inaungwa mkono | Malengo `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq`, na `--experimental-macaq-refine` ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (ukadiriaji bandia wa STE na mafunzo yanayolingana na utekelezaji) | 2024–2026 | sehemu | Kiigaji cha STE [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) na utoaji huduma wa nakala za QAT zilizofunzwa awali (k.m., Gemma 4 QAT) hufanya kazi, lakini `--qat-refine` wakati wa ubadilishaji kwa sasa inakataliwa (`unwiredOptions` katika [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [#616](https://github.com/goodmai/basalt/issues/616)). |
| Biti-4 asilia: NVFP4 na MXFP4 | 2025–2026 | inaungwa mkono | Ujumuishaji kamili wa `nvfp4` na `mxfp4` katika [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), uingizaji bila upotevu wa NVIDIA ModelOpt NVFP4 ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)), na LoRA juu ya `nvfp4`/`mxfp4` ([#675](https://github.com/goodmai/basalt/issues/675)). Mafunzo ya maunzi ya W4A4 kwenye Blackwell/MI355X yapo nje ya upeo wa Apple Silicon. |
| e-means (EMA mini-batch k-means kwa vitabu vya misimbo na vipachiko) | 2026 | sehemu | Algoriti kuu imetekelezwa katika `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) na [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045)); ujumuishaji katika MACaQ ([#929](https://github.com/goodmai/basalt/issues/929)), muunganisho na LeJEPA ([#930](https://github.com/goodmai/basalt/issues/930)), na kichwa cha makundi ([#937](https://github.com/goodmai/basalt/issues/937)) bado yanaendelea. |
| Quality Suite (mchepuko wa KL, top-1, na PPL dhidi ya rejea ya BF16) | 2026 | inaungwa mkono | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. Upatanisho wa Mapendeleo, Unyonyaji Maarifa, na Mafunzo ya Baada ya RL (2022–2026)

| Mbinu / utaratibu | Sura (mwaka) | Hadhi katika `basalt` | Mahali katika `basalt` (alama, faili, suala) |
|---|---|---|---|
| RLHF kwa PPO (modeli ya zawadi + mkosoaji wa PPO-ptx) | 2022 | inaungwa mkono | Mfunzaji mfupi wa uti wa mgongo wa pamoja (`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)): kichimbaji kilichogandishwa cha hali ya mwisho iliyofichika, `reward_head` ya Bradley–Terry, mbadala uliokatwa + mkosoaji `value_head` wenye GAE, kikomo cha KL cha Schulman `[-20, 20]`, na nanga ya NLL ya `ppo-ptx` (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO na ADPO | 2023 | inaungwa mkono | DPO ya nje ya mtandao kupitia `basalt models train --dpo-pairs` ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)) yenye walinzi wa kuanguka kwa entropia (`--max-sharpening-tax`, `--min-entropy`), pamoja na ADPO ya vipande + EMA kupitia MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO na RLVR | 2024–2025; B4 | inaungwa mkono | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134)) inatekeleza Clip-Higher, `DynamicPromptPool`, `loss_type="dapo"` ya kiwango cha tokeni, uundaji wa urefu kupita kiasi, na vithibitishaji vya hakika (`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, `code` ya nje ya mtandao `@sha256:`). |
| ORPO, SimPO, KTO, RLOO, na GDPO | 2024–2026 | inaungwa mkono | Hasara zisizo na modeli rejea (`ORPO`, `SimPO`) na `KTO` isiyo na jozi katika [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, hatua mbili SFT→SimPO `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)); faida zilizosawazishwa za `RLOO` na `GDPO` za chaneli nyingi katika [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| Unyonyaji wa maarifa na kufikiri (Sequence KD na On-Policy Reverse KL) | 2025 | inaungwa mkono | `basalt models distill` yenye `--include-reasoning`, `--filter verify`, na `--on-policy` kupitia `/v1/score` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |

### 4. Uunganishaji, Upasuaji wa Uzito, Usanifu-Pamoja wa KV, na Mageuzi ya Maelekezo (2023–2027)

| Mbinu / utaratibu | Sura (mwaka) | Hadhi katika `basalt` | Mahali katika `basalt` (alama, faili, suala) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT), na MoE-LoRA | 2023–2025; B5 | inaungwa mkono | `basalt models compose` (`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `moe` yenye `--moe-shared-a`/`--moe-dataset`), mafunzo/utoaji huduma wa `--adapter-method moe-lora` na ubadilishaji `--moe-fuse-mean`, REST `POST /v1/models/compose`, MCP `adapter_compose` na `train_experts`; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (ujihariri wa uzito bila mwinuko) | 2026 | inaungwa mkono | Injini ya majaribio ya v1/v2 (`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit`; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)); Itifaki 2, operandi za Session-8, ubanaji wa muktadha, na daraja la WSC/DKE vinafuatiliwa katika [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074). |
| Audit / Heal Vocab (uponyaji wa safumlalo za tokeni zisizofunzwa) | 2026 | inaungwa mkono | `basalt models audit-vocab` ([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab` ([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)), na [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (kikusanyaji cha nafasi ya uzito `.bwst` na uhariri wa `.bwse`) | 2026 | bado | Mradi mkubwa wa kimuundo [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) na ujumuishaji [#1074](https://github.com/goodmai/basalt/issues/1074); hakuna msimbo katika `Sources/` bado. |
| Usanifu-pamoja wa kache ya KV: LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | bado | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift), na nafasi za majina za adapta zilizotengwa ([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)) zinaungwa mkono, bila uwekaji kiraka wa uzito wa kianalitiki wa PatchKV au kache ya KV ya pamoja katika LoRA nyingi. |
| Mageuzi ya maelekezo na msururu wa BetterTogether (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027; B6 | sehemu | Kiboreshaji asilia cha Pareto cha `dspy.GEPA` hakijajengwa ndani; kiboreshaji cha ndani [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90)) na ndoano za injini kwa mzunguko wa nje wa `sb-ai-lab/evolution` ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)) zimetekelezwa. |
| Urekebishaji wa ndani na shirikishi (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027; B6 | sehemu | Mafunzo ya ndani ya adapta juu ya misingi iliyokadiriwa kwenye Apple Silicon MLX yanaungwa mkono kikamilifu katika `basalt` na `mlx_lm.lora`; [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) na [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) hazijaunganishwa na CLI/seva, na Per-FedLoRA / FedMed-LoRA hazijatekelezwa. |

### 5. Mawimbi 12–17 & `v0.18.0` Pareto ya Ukadiriaji wa Vipimo, MACaQ, Upcycling, Asili ya Vifurushi, na Usawa wa Uzito Halisi (2026–2027)

| Mbinu / utaratibu | Sura (mwaka) | Hadhi katika `basalt` | Mahali katika `basalt` (alama, faili, suala) |
|---|---|---|---|
| Pareto ya Ukadiriaji wa Vipimo ya Apple Silicon & Urekebishaji wa Vigezo vya Nje (Mawimbi 12–17) | 2026; #1214 | inaungwa mkono | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, Zero-Swap Watchdog juu ya `vm_stat`), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md), na [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Kontena la `.bslt` RFC-001 & Asili ya Lockfile (`BSL-301`..`BSL-303`) | 2026; RFC-001 | inaungwa mkono | Ufungaji wa kifurushi cha `.bslt` kilichopangwa kwa KiB 16 & mmap bila nakala (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) pamoja na `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Usawa wa Modeli & Ukadiriaji wa Mawimbi 12–17 (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | inaungwa mkono | `Qwen4` MACaQ + vipengele vya Metal vilivyounganishwa ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`), na `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| Mazingira Yanayobadilika ya Utekelezaji & Upangaji wa Topolojia Unaobadilika (`BSL-101..402`) | 2026–2027 | inaungwa mkono | `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, `BSL-401` exotic IR), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`), na `BSL-202` (`AdaptiveKVScheduler`) zikitekeleza bajeti za UMA zilizokadiriwa/kurekebishwa ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Kiini cha Metal kilichounganishwa cha `MACaQ` & ukadiriaji wa uzito halisi wa 3D MoE / W4A4–W4A8 (`v0.18.0`) | 2026 | inaungwa mkono | Kiini cha Metal kilichounganishwa cha `MACaQ`, ukubali usiotegemea skela, uvunjaji wa sare wa E2M1, ufunguaji wa 3D MoE MACaQ GGUF, `screenMXFP4`, DiT BF16 `preScale`, na mbadala wa W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| Upcycling ya QK-Norm ya Qwen3 ya `PHOTON` & umahiri unaothibitishwa wa `TS Solver v3 95%` (`v0.18.0`) | 2026 | inaungwa mkono | Upcycling ya hiari ya QK-Norm kutoka Qwen3 kwenda `PHOTON` ikiwa na `L=1` `recGen`, mzunguko kamili wa kache chache, mpangilio wa safu wa U-Net, na uanzishaji wa daraja ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)), pamoja na **TS Solver v3 95%** (umahiri wa 95.00% wa vikapu 7 `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| Ukamilishaji wa uzito halisi wa aina nyingi wa `v0.18.0` & `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | inaungwa mkono | Ukamilishaji wa uzito halisi kwa `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, na `Theta-3B`, pamoja na utumiaji upya wa PromptCache ya `Qwen4-35B-A3B` na `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) `ForwardProbe` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**Jumla (imesasishwa kupitia Mawimbi 12–17 & `v0.18.0`, 2026-12-11): safumlalo 40 — 28 zinaungwa mkono, 5 sehemu, 7 bado.**

## **Marejeleo**

Fahirisi ya marejeleo inajumuisha **vyanzo vikuu 141** (makala za kisayansi, tafiti za kimfumo, ripoti za kiufundi, na hazina huria za 2018–2027) ambavyo maandishi ya monografia yanavirejelea:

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
