# **Évolution chronologique des méthodes d'affinage (fine-tuning) des grands réseaux de neurones (2018–2027) : taxonomie, mécanismes mathématiques, benchmarks et protocoles**

**Auteur :** Aleksei Boklag · **Licence :** texte [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr), listings de code MIT · Publié dans [basalt](https://github.com/goodmai/basalt), le 3 décembre 2026 · Partie II (suite de la [Monographie 1](evo.fr.md)) · Recueil d'exercices : issue [#1075](https://github.com/goodmai/basalt/issues/1075) · Traduit de l'original russe avec l'aide de l'IA ; la [version russe](finetune.ru.md) fait foi. · Langues : [Русский](finetune.ru.md) · [English](finetune.en.md) · **Français** · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **Introduction**

L'évolution de l'affinage (*fine-tuning*) des grands réseaux de neurones entre 2018 et 2027 constitue une transition continue d'une mise à jour coûteuse de l'ensemble des paramètres du modèle vers une adaptation de précision de sous-espaces de faible dimension, des matrices 4 bits natives matériellement et des politiques stochastiques de raisonnement. Le moteur principal de ce processus a été la croissance exponentielle de l'échelle des architectures de base — de 120 millions de paramètres pour GPT-1 et 1,5 milliard pour GPT-2 à 175 milliards pour GPT-3 et une estimation de 1,76 billion pour les modèles de classe GPT-4 (selon la synthèse de Wang et al., 2025) — qui a dépassé la croissance de la capacité et de la bande passante mémoire vidéo des accélérateurs. Les méthodes d'affinage efficace en paramètres (PEFT — *Parameter-Efficient Fine-Tuning*) ont permis d'adapter les modèles de langage, de diffusion et multimodaux à des tâches spécialisées en n'entraînant que moins de 0,01–1 % du nombre total de paramètres, en réduisant les besoins en VRAM d'un facteur 3 à 16 et en atteignant souvent la parité, voire la supériorité, par rapport à l'affinage complet (*Full Fine-Tuning*, FFT).  
Une énumération bibliographique directe de plus d'un millier de publications individuelles dans un seul rapport analytique étant peu praticable, le socle empirique de cette étude repose sur la synthèse de coupes scientométriques, de méta-revues évaluées par les pairs et de sources primaires couvrant plusieurs milliers de travaux de 2018–2026 (à fin 2026, avec extrapolation des tendances industrielles confirmées vers 2027). Le volume annuel total des publications scientifiques sur la modélisation du langage est passé de 3 050 articles en 2020 à 96 922 articles en 2025 ; une revue systématique dédiée à l'adaptation et à la précision factuelle des LLM (2021–2025) a indexé 818 articles primaires issus d'IEEE Xplore, arXiv, ACM DL, ScienceDirect et SpringerLink ; une analyse bibliométrique des petits modèles de langage économes en énergie (2021–2026) a relevé un bond de 3 articles en 2021 à 256 en 2024 et 735 en 2025. L'article fondateur sur LoRA (Hu et al., 2021) a dépassé 26 600 citations sur Semantic Scholar en 2026, et le travail sur QLoRA (Dettmers et al., 2023) près de 6 500 citations (les auteurs ayant eux-mêmes entraîné plus de 1 000 modèles au cours d'un seul cycle empirique). Les principales revues taxonomiques publiées dans *Nature Machine Intelligence* (Ding et al., 2023 ; 1 387 citations), *arXiv:2403.14608* (Han et al., 2024 ; 837 citations), *Artificial Intelligence Review* (Wang et al., 2025 ; plus de 100 méthodes), *IEEE TPAMI* (Xu et al., 2026), *TACL* (2026) et *Findings of EMNLP* (Ploner & Akbik, 2026) confirment que les variantes de la famille LoRA représentent environ 70 % de toutes les innovations méthodologiques du PEFT moderne.  
Toute l'histoire de l'affinage se découpe en trois vagues technologiques. La première vague (2018–2022) a résolu le problème de l'explosion paramétrique, en passant du dégel couche par couche et des modules adaptateurs intégrés à la reparamétrisation linéaire sans latence à l'inférence (LoRA) et à l'alignement sur les préférences humaines via RLHF/PPO. La deuxième vague (2023–2024) a surmonté la barrière de VRAM et l'écart d'optimisation par rapport à l'affinage complet grâce à la quantification 4 bits (QLoRA), à l'allocation adaptative des rangs (AdaLoRA), à la décomposition des poids en amplitude et direction (DoRA), à l'initialisation spectrale (PiSSA, OLoRA), à la projection des gradients (GaLore) et à la suppression du modèle de récompense ou de critique (DPO, ORPO, SimPO, GRPO). La troisième vague (2025–2027) a déplacé le centre de gravité du simple apprentissage supervisé (SFT) vers l'apprentissage par renforcement sur récompenses vérifiables pour le raisonnement (RLVR : DeepSeek-R1, DAPO), l'entraînement 4 bits natif matériellement (NVFP4, MXFP4), la composition dynamique de micro-adaptateurs (MoE-LoRA, LoRA Soups), la co-conception avec la compression du cache KV et un filtrage économique strict combinant modification des poids et évolution automatisée des prompts (DSPy + GEPA).

## **Classification des approches d'affinage**

Dans les méta-revues de 2023–2026, la division tripartite classique du PEFT (méthodes additives, sélectives et de reparamétrisation) a été étendue à sept classes fonctionnelles englobant également l'optimisation de la mémoire des gradients, l'entraînement tenant compte de la quantification, l'alignement des politiques et la composition d'adaptateurs.

| Classe d'approches | Mécanisme clé | Techniques représentatives | Part de paramètres entraînables | Latence à l'inférence | Compromis principal |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Affinage complet et projection de gradients** | Mise à jour de tous les poids $W \in \mathbb{R}^{d \times k}$ directement ou par projection de faible rang des gradients et des états de l'optimiseur | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100 % (mise à jour de rang plein) | Nulle | Expressivité maximale sans plafond de faible rang, mais risque accru d'oubli catastrophique |
| **2. Méthodes additives (modules et prompts souples)** | Insertion de nouvelles couches séquentielles/parallèles (« goulots d'étranglement ») ou de préfixes continus entraînables sur une base gelée | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0,02–6,0 % | Ralentissement de 20–60 % (sauf (IA)³) | Forte modularité, mais hausse de la latence d'inférence et consommation de la fenêtre de contexte pour les préfixes |
| **3. Méthodes sélectives et parcimonieuses (Selective / Sparse)** | Dégel d'un sous-ensemble restreint de poids existants ou apprentissage de masques parcimonieux dans le domaine spatial ou en ondelettes | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0,01–0,5 % | Nulle (après addition) | Capacité à former des mises à jour de rang plein (WaveFT), mais vectorisation matérielle plus difficile des gradients parcimonieux |
| **4. Reparamétrisation (famille LoRA)** | Approximation de l'incrément de poids $\Delta W$ par un produit de matrices de faible rang, une décomposition de norme ou des bases spectrales | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0,01–1,5 % | Nulle (après fusion $W_0 + \Delta W$) | Équilibre optimal entre qualité et vitesse ; forte sensibilité au taux d'apprentissage et au choix des modules (all-linear) |
| **5. Affinage tenant compte de la quantification (Q-PEFT / FP4 QAT)** | Stockage de la base en 2–4 bits avec déquantification à la volée (NF4) ou multiplications matricielles 4 bits natives (NVFP4/MXFP4) | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0,1–1,5 % (ou 100 % en QAT) | Nulle (en FP4 natif ou QA-LoRA) | Économie de VRAM jusqu'à 75–79 %, mais en QLoRA classique la fusion directe d'un adaptateur 16 bits dans une base 4 bits perd en précision |
| **6. Alignement sur les préférences et post-entraînement par RL** | Optimisation de la politique sur des préférences par paires, des signaux binaires ou des vérificateurs déterministes (RLVR) | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | Modèle complet ou LoRA (jusqu'à $r = 1$) | Nulle | Le RL généralise mieux aux raisonnements complexes que le SFT (enclin à mémoriser), mais exige un contrôle de l'entropie |
| **7. Composition, fusion et évolution des prompts** | Combinaison d'adaptateurs indépendants dans l'espace des poids (merging), routage par token (MoE-LoRA) ou compilation évolutionnaire d'instructions | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0 % (merging / GEPA) ou petit routeur | De nulle à minimale | Atténue les conflits entre tâches (« effet de balançoire ») et remplace souvent l'entraînement des poids sur petits jeux de données |

L'intérêt pratique de cette classification est dicté par trois contraintes systémiques de l'entraînement des réseaux de neurones : le volume des états de l'optimiseur, la mémoire des poids de base et des activations lors de la rétropropagation, ainsi que la latence lors du service des requêtes. Dans les premiers travaux de 2019–2021, la réduction du nombre de paramètres entraînables était souvent assimilée à une économie proportionnelle de mémoire GPU. Toutefois, l'audit empirique à grande échelle de Lialin et al. (2023) et l'analyse des activations de Zhang et al. (2023) ont montré que cette relation est non linéaire : même en gelant 99,5 % des poids du réseau de base, la rétropropagation à travers les adaptateurs exige de conserver les activations intermédiaires, et la base gelée à 65 milliards de paramètres en format 16 bits occupe à elle seule environ 130 Go. C'est précisément la levée séquentielle de ces verrous — d'abord les états de l'optimiseur, puis le stockage de la base, puis les activations et enfin la qualité du raisonnement — qui a gouverné toute la logique chronologique du domaine.

## **2018–2019 : Transfert universel de connaissances et premiers adaptateurs additifs**

### **2018 : ULMFiT et la naissance de l'affinage stable des modèles de langage**

Avant 2018, le transfert d'apprentissage en traitement automatique des langues (TAL) se limitait principalement au transfert de plongements lexicaux statiques dans la première couche du réseau. L'article de Jeremy Howard et Sebastian Ruder **ULMFiT** (*Universal Language Model Fine-Tuning*, ACL 2018) a montré qu'un modèle de langage pré-entraîné peut être affiné intégralement et de manière stable sur une tâche cible sans oubli catastrophique. Les auteurs ont formulé un protocole en trois étapes (pré-entraînement sur corpus général → affinage du modèle de langage sur textes du domaine → affinage du classifieur) et introduit trois procédés algorithmiques devenus des standards pratiques :

> 1. **Affinage discriminatif (Discriminative Fine-Tuning).** Puisque les couches inférieures extraient des traits linguistiques généraux tandis que les couches supérieures encodent la sémantique du domaine, les paramètres $\theta$ sont partitionnés en couches $\{\theta^1, \dots, \theta^L\}$ dotées d'un pas d'apprentissage décroissant géométriquement :
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> Le diviseur 2,6, ajusté empiriquement, protège les représentations fondamentales des couches inférieures contre toute dégradation.  
> 2. **Calendrier triangulaire incliné du taux d'apprentissage (Slanted Triangular Learning Rates, STLR).** Le taux d'apprentissage $\eta_t$ croît d'abord linéairement et rapidement sur une fraction $\text{cut\_frac}$ des itérations (typiquement 0,1 du nombre total de pas $T$), puis décroît régulièrement selon un rapport minimum/maximum $\text{ratio}$ (typiquement 32) :
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{si } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{sinon} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> Ce schéma a posé les bases des calendriers modernes avec échauffement et décroissance (*warmup + decay*).  
> 3. **Dégel progressif (Gradual Unfreezing).** Lors de la phase de classification, l'entraînement démarre uniquement sur la dernière couche, puis dégèle une couche inférieure supplémentaire à chaque époque.

Sur six benchmarks de classification de texte, ULMFiT a réduit les taux d'erreur de 18–24 % (dont 23,7 % sur AG News) et, avec seulement 100 exemples étiquetés, a égalé la qualité d'un entraînement à partir de zéro sur un jeu 100 fois plus volumineux.

### **2019 : Adaptateurs additifs de Houlsby (Bottleneck Adapters)**

Avec le passage de l'industrie aux transformeurs (BERT, GPT-2), on a constaté que l'affinage complet engendre une copie distincte de plusieurs gigaoctets de poids pour chaque tâche. En 2019, Neil Houlsby et ses coauteurs (ICML 2019) ont présenté **Adapter Tuning** (les adaptateurs de Houlsby, *AdapterH*) — la première méthode PEFT systématique pour architectures à transformeurs.  
Tous les poids initiaux du réseau sont gelés, et des modules compacts à architecture en « goulot d'étranglement » (*bottleneck*) munis d'une connexion résiduelle sont insérés après les sous-couches d'auto-attention et de FFN :  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

où la matrice $W_{\text{down}} \in \mathbb{R}^{d \times r}$ compresse la représentation cachée $h \in \mathbb{R}^d$ vers une dimension $r \ll d$, $f(\cdot)$ est une activation non linéaire et $W_{\text{up}} \in \mathbb{R}^{r \times d}$ restaure la dimensionnalité. L'initialisation des poids de l'adaptateur à des valeurs proches de zéro garantit qu'au démarrage le bloc se comporte presque comme une application identité. En n'entraînant que 0,1–6 % des paramètres, les adaptateurs de Houlsby ont atteint le niveau de l'affinage complet. Une variante plus sobre, **AdapterP** (Pfeiffer et al., 2020/2021), n'a conservé qu'un seul adaptateur après le FFN et LayerNorm. Toutefois, les analyses comparatives ultérieures ont mis en évidence deux défauts majeurs de la famille : AdapterP perdait jusqu'à 15 points de pourcentage face à AdapterH à mesure que la taille du modèle croissait, et l'ajout séquentiel de couches augmentait la latence d'inférence de 20–60 %.

## **2020 : Adaptation parcimonieuse et hypothèse de faible dimensionnalité intrinsèque**

En 2020, deux nouvelles pistes se sont dessinées : la mise à jour sélective et parcimonieuse des poids initiaux, et la justification théorique de la compression de l'espace d'adaptation. Dans la méthode **Diff Pruning** (Guo et al., ACL 2020/2021), les poids mis à jour s'écrivent $\theta = \theta_0 + \delta$, avec une approximation différentiable de la norme $L_0$ imposée sur le vecteur d'incréments $\delta$ via des masques stochastiques :

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

Bien que seuls environ 0,5 % des paramètres soient modifiés après l'entraînement, la phase d'entraînement exige de stocker des masques denses et des gradients de dimension pleine (jusqu'à 200 % du nombre de paramètres de la base), ce qui a limité son adoption pratique. La même année, Zhao et al. (EMNLP 2020) ont démontré la compétitivité de l'apprentissage de masques binaires par-dessus des modèles de langage gelés.  
La percée théorique majeure de l'année a été l'article d'Aghajanyan et al. **« Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning »** (2020 / ACL 2021). En optimisant un vecteur compact $\theta^d \in \mathbb{R}^d$ projeté dans l'espace complet des poids $\mathbb{R}^D$ par transformée rapide Fastfood ($\theta^D = \theta_0^D + P(\theta^d)$ — schéma *Intrinsic SAID*), les auteurs ont mesuré la dimensionnalité intrinsèque $d_{90}$ (nombre minimal de degrés de liberté pour atteindre 90 % de la qualité de l'affinage complet). Pour RoBERTa-base (125M paramètres), $d_{90}$ n'était que de 896 paramètres (contre 0,3M dans LoRA ensuite), et plus le pré-entraînement du modèle était massif, plus sa dimensionnalité intrinsèque sur les tâches cibles devenait *faible*. Cette loi a directement préparé la percée conceptuelle de 2021.

## **2021 : Révolution LoRA, affinage sélectif et prompts souples**

### **LoRA (Low-Rank Adaptation, Hu et al.)**

En juin 2021, des chercheurs de Microsoft Research ont publié **LoRA** (ICLR 2022), devenu la norme de référence de l'affinage efficace en paramètres. Transposant l'hypothèse de faible dimensionnalité intrinsèque à l'*incrément* $\Delta W$ de chaque matrice linéaire $W_0 \in \mathbb{R}^{d \times k}$ du transformeur, LoRA gèle $W_0$ et représente la mise à jour comme le produit de deux matrices de faible rang $B \in \mathbb{R}^{d \times r}$ et $A \in \mathbb{R}^{r \times k}$ avec $r \ll \min(d, k)$ :

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

Ici, $\alpha$ est un hyperparamètre de mise à l'échelle (souvent fixé à 16/32 ou proportionnel au rang $\alpha = 2r$) qui stabilise l'amplitude de la mise à jour lorsque $r$ varie.  
L'initialisation garantit que le départ de l'entraînement coïncide exactement avec le modèle de base : la matrice $A$ est initialisée par un bruit gaussien aléatoire (ou une distribution uniforme de Kaiming dans la bibliothèque Hugging Face PEFT) et $B$ strictement à zéro, ce qui donne $\Delta W = BA = 0$ au pas zéro. L'atout d'ingénierie décisif réside dans la linéarité de la transformation : une fois l'entraînement terminé, l'adaptateur s'additionne mathématiquement aux poids de base :

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

assurant un **surcoût nul à l'inférence** — le modèle fonctionne avec exactement la même latence que le réseau initial. Du point de vue de la dynamique d'optimisation, les gradients par rapport aux matrices de l'adaptateur s'écrivent :

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

Pour un faible pas d'apprentissage $\eta$, la variation effective de la matrice par itération s'approxime par $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$, autrement dit LoRA agit mathématiquement comme un compresseur implicite des gradients complets de la couche de base.  
Sur GPT-3 175B, l'application de LoRA ($r = 4$ sur les projections $W_q, W_v$) a réduit le nombre de paramètres entraînables d'un facteur 10 000 (à 4,7M, soit ~0,003–0,01 % de la base), divisé par trois la consommation de VRAM à l'entraînement (de 1,2 To à 350 Go), comprimé la taille du point de sauvegarde de 350 Go à 35 Mo (permettant de stocker 100 adaptateurs spécialisés dans 354 Go au lieu de 35 To) et accéléré l'entraînement d'environ 25 % (débit sur V100 passé de 32,5 à 43,1 tokens/s). Parallèlement, sur MNLI-matched, LoRA a obtenu 91,7 % contre 89,5 % pour l'affinage complet.

### **Axes parallèles de 2021 : BitFit, Prefix/Prompt Tuning, Compacter et FishMask**

La même année se sont structurées des branches alternatives de PEFT permettant l'adaptation sans factorisation matricielle des poids. **BitFit** (Ben-Zaken et al., 2021 / ACL 2022) a montré que le dégel des seuls vecteurs de biais (*bias*) — environ 0,05–0,1 % des paramètres — fournit des résultats compétitifs en NLU. **Prefix-Tuning** (Li & Liang, 2021) a injecté des vecteurs-préfixes continus entraînables $P_K, P_V \in \mathbb{R}^{l_p \times d}$ dans les clés et valeurs de chaque couche d'attention — $\text{Attn}(Q, [P_K; K], [P_V; V])$ — en s'appuyant durant l'entraînement sur un MLP auxiliaire pour stabiliser la convergence. **Prompt Tuning** (Lester et al., 2021) a simplifié l'idée en « tokens souples » placés uniquement à l'entrée du réseau (~0,1 % des paramètres), montrant la disparition de l'écart avec l'affinage complet au-delà de 10 milliards de paramètres, tandis que **P-Tuning** (Liu et al.) a introduit un placement flexible des prompts avec encodeur LSTM. Enfin, **Compacter** (Karimi Mahabadi et al., 2021) a comprimé les adaptateurs à 0,05–0,07 % des paramètres via des produits de Kronecker hypercomplexes, et **FishMask** (Sung et al., 2021) a utilisé une approximation diagonale de la matrice de Fisher pour entraîner sélectivement les 0,01–0,5 % de poids les plus significatifs.

## **2022 : Unification du PEFT, mise à l'échelle des activations et naissance du RLHF**

### **Vision unifiée du PEFT, (IA)³, DyLoRA et produits tensoriels**

En 2022, l'étude **Towards a Unified View of Parameter-Efficient Transfer Learning** (He et al., ICLR 2022) a ramené les adaptateurs, Prefix-Tuning et LoRA à un schéma mathématique unifié de modification des états cachés de la forme $h \leftarrow h + s \cdot \Delta h$. Sur cette base sont nées des architectures hybrides telles que **MAM Adapter** (combinaison d'adaptateurs parallèles mis à l'échelle dans le FFN et de préfixes dans l'attention ; 0,5 % des paramètres) et **UniPELT** (Mao et al., ACL 2022 ; combinaison par portes de LoRA, préfixes et adaptateurs ; 1,0 % des paramètres), bien que des tests indépendants aient ensuite révélé une sensibilité accrue aux hyperparamètres en régime de ressources contraintes.  
Simultanément sont apparus trois mécanismes alternatifs importants de paramétrisation. La méthode **(IA)³** (*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022) a remplacé les adaptateurs matriciels par une mise à l'échelle élément par élément des activations via trois vecteurs entraînables $l_k, l_v, l_{\text{ff}}$ :

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

En ne mobilisant que 0,02 % des paramètres, (IA)³ a montré que le PEFT *few-shot* surpasse l'apprentissage en contexte en précision tout en étant nettement moins coûteux à l'inférence. L'algorithme **DyLoRA** (Valipour et al., 2022) a introduit une troncature stochastique des rangs (par analogie avec le *Nested Dropout*), entraînant une unique paire $(A, B)$ simultanément pour toute une plage de rangs $b \in [1, r_{\max}]$ sans ré-exécutions. Un gain d'expressivité algébrique a été apporté par **LoHa** (produit d'Hadamard de facteurs de faible rang) et **KronA** (produit de Kronecker, 0,07 % des paramètres).

### **InstructGPT et l'avènement du RLHF/PPO**

En 2022, l'objectif même de l'affinage a connu une mutation radicale. L'étude **InstructGPT** d'OpenAI (Ouyang et al., 2022) a démontré que le seul apprentissage supervisé (SFT) ne suffit pas pour suivre des intentions complexes de l'utilisateur et a consacré le pipeline **RLHF** (*Reinforcement Learning from Human Feedback*) en trois étapes :

> 1. **Affinage supervisé (SFT)** sur des démonstrations d'experts afin d'obtenir la politique de base $\pi_{\text{SFT}}$.  
> 2. **Entraînement d'un modèle de récompense (Reward Model)** $r_\phi(x, y)$ sur des paires de réponses $(y_w \succ y_l \mid x)$ classées par des humains dans le cadre du modèle de Bradley–Terry :
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **Optimisation de la politique via PPO (PPO-ptx) :** maximisation de la récompense prédite sous pénalité KL limitant la dérive par rapport à $\pi_{\text{ref}} = \pi_{\text{SFT}}$ (protection contre le *reward hacking*) et mélange de gradients de pré-entraînement :
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

L'effet fut spectaculaire : les évaluateurs préféraient les réponses d'un modèle InstructGPT aligné de 1,3 milliard de paramètres à celles de GPT-3 de base à 175 milliards de paramètres. Cependant, la nécessité de maintenir simultanément en mémoire quatre modèles lourds (politique, modèle de référence, modèle de récompense et critique) ainsi que l'instabilité de PPO ont déclenché une vague de simplifications en 2023–2025.

## **2023 : Quantification (QLoRA), rangs adaptatifs (AdaLoRA), contexte long, DPO et fusion d'adaptateurs**

Après la publication des poids ouverts de LLaMA, l'année 2023 a apporté des percées simultanées sur cinq fronts : budgétisation adaptative des rangs, entraînement 4 bits sur un seul GPU, extension du contexte, alignement sans critique et fusion d'adaptateurs.

### **AdaLoRA : allocation adaptative du budget de rangs (Zhang et al., ICLR 2023)**

La LoRA standard attribue le même rang fixe $r$ à toutes les couches et matrices $(W_q, W_k, W_v, W_o, \text{MLP})$, alors que la contribution de chaque module à l'adaptation diffère fortement. **AdaLoRA** (Zhang et al., 2023) paramétrise la mise à jour sous une forme imitant la décomposition en valeurs singulières (SVD), sans le coût d'une SVD exacte à chaque pas :

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

où $P \in \mathbb{R}^{d_1 \times r}$ et $Q \in \mathbb{R}^{r \times d_2}$ représentent les vecteurs singuliers gauches et droits, et $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ est la matrice diagonale des valeurs singulières. L'orthogonalité est maintenue par une pénalité dans la fonction de perte :

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

L'importance de chaque triplet $(P_{*, i}, \lambda_i, Q_{i, *})$ est évaluée par le produit poids-gradient $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$. Pour atténuer le bruit stochastique, une sensibilité lissée exponentiellement $\bar{I}^{(t)}$ et une estimation d'incertitude $U^{(t)}$ sont introduites :

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

Le score final $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ est agrégé par triplet. En partant d'un rang initial élevé $r_{\text{init}}$, un planificateur global annule progressivement les $\lambda_i$ les moins significatifs dans les couches « excédentaires », réallouant le budget aux blocs FFN critiques et aux couches supérieures d'attention. Sur DeBERTaV3-base (GLUE), AdaLoRA (1,27M de paramètres) a atteint 89,46 % en moyenne contre 88,50 % pour LoRA (1,33M) et 88,25 % pour l'affinage complet, et avec un budget inférieur à 0,1 % des paramètres a apporté +1,2 % de F1 sur SQuAD 2.0.

### **QLoRA : démocratisation 4 bits de l'affinage (Dettmers et al., NeurIPS 2023)**

Bien que LoRA ait fortement réduit la mémoire des états de l'optimiseur, le chargement même du modèle de base en BF16 demeurait le verrou principal. **QLoRA** (Dettmers et al., mai 2023) a abaissé la VRAM requise pour affiner un modèle de 65 milliards de paramètres de plus de 780 Go à moins de 48 Go, permettant l'entraînement sur un seul GPU sans dégrader la qualité d'un entraînement 16 bits. L'architecture QLoRA repose sur trois innovations :

> 1. **4-bit NormalFloat (NF4).** Type de données 4 bits optimal du point de vue de la théorie de l'information pour des poids distribués selon une loi normale $\mathcal{N}(0, \sigma^2)$. Contrairement à l'INT4 uniforme, les 16 niveaux de quantification de NF4 sont construits à partir des quantiles de la loi normale centrée réduite (7 niveaux négatifs, un 0 exact et 8 niveaux positifs normalisés sur $[-1, 1]$), concentrant la résolution près de zéro :
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> Les 16 niveaux NF4 calculés : [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **Double quantification (Double Quantization, DQ).** Avec une quantification par blocs de taille 64, les constantes d'échelle $c_2^{\text{FP32}}$ consomment $32 / 64 = 0,500$ bit par paramètre. Une seconde quantification de ces constantes en FP8 8 bits par blocs de 256 avec constantes de second niveau $c_1^{\text{FP32}}$ réduit le surcoût à $8/64 + 32/(64 \cdot 256) \approx 0,127$ bit par paramètre — soit une économie nette de 0,373 bit par paramètre (environ 3,03 Go pour un modèle 65B).  
> 3. **Optimiseurs paginés (Paged Optimizers).** Utilisation de CUDA Unified Memory pour décharger automatiquement par pages les états d'AdamW vers la RAM système lors des pics d'activations (gradient checkpointing sur séquences longues) et les ramener en VRAM au pas de mise à jour.

Lors des passes avant et arrière, les poids sont déquantifiés à la volée de NF4 vers le format de calcul BF16, mais les gradients des poids ne sont calculés que pour les adaptateurs 16 bits $L_1, L_2$ :

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

En moyenne sur MMLU 5-shot pour LLaMA 7B–65B (Alpaca et FLAN v2), QLoRA avec NF4+DQ a obtenu 53,1 % contre 53,0 % en BF16 et 52,2 % en FP4, et le modèle affiné **Guanaco 65B** a atteint 99,3 % de la qualité de ChatGPT sur Vicuna en 24 heures sur un seul GPU.  
Une limite critique de QLoRA classique restait la perte de précision lors de la fusion directe d'un adaptateur 16 bits dans une base 4 bits (nécessitant de recharger la base BF16 pour fusionner), ainsi que la divergence en mode 2 bits due à l'erreur initiale de quantification $W - q_N(W)$. Fin 2023 sont apparues deux solutions dédiées. **LoftQ** (Li et al., octobre 2023 / ICLR 2024) alterne itérativement quantification du résidu et initialisation SVD de l'adaptateur avant le début de l'entraînement :

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

En mode 2 bits NF2 sur DeBERTaV3-base, LoftQ a apporté plus de +8 points de pourcentage sur MNLI (87,3–88,0 % contre 76,5–79,9 % pour QLoRA) et convergé de façon stable sur CoLA (59,1–60,5), là où QLoRA divergeait. De son côté, **QA-LoRA** (Xu et al., 2023 / ICLR 2024) a aligné la dimensionnalité des adaptateurs sur les groupes de quantification, permettant la fusion des poids directement dans l'espace quantifié sans repasser en FP16.

### **Autres innovations clés de 2023 : activations, compression, contexte long, DPO et fusion**

Parallèlement à QLoRA et AdaLoRA, les chercheurs ont levé cinq autres goulets d'étranglement systémiques. **LoRA-FA (Frozen-A)** (Zhang et al., août 2023) a résolu le problème de mémoire liée aux *activations* : geler la matrice $A$ initialisée aléatoirement et n'entraîner que $B$ permet de ne conserver lors de la rétropropagation que la projection comprimée $XA \in \mathbb{R}^{b \times s \times r}$ occupant $8 b s r L$ octets en format 16 bits ($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), réduisant le pic de VRAM sur LLaMA2-7B de 55,6 Go à 42,3 Go (jusqu'à 1,4× d'économie). **VeRA** (Kopiczko et al., octobre 2023 / ICLR 2024) a gelé des matrices aléatoires partagées entre toutes les couches $A$ et $B$ (reconstruites à partir d'une graine unique) et n'a laissé entraînables que deux vecteurs diagonaux d'échelle $d$ et $b$ :

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

réduisant le nombre de paramètres de $2 L_{\text{tuned}} d_{\text{model}} r$ à $L_{\text{tuned}}(d_{\text{model}} + r)$ et comprimant le fichier d'adaptateur d'un facteur 10 à 100 (à quelques centaines de kilo-octets). **rsLoRA** (Kalajdzievski, novembre 2023) a éliminé l'évanouissement des gradients aux rangs élevés ($r \ge 64$) en remplaçant le coefficient $\alpha / r$ par le facteur stabilisé par le rang $\alpha / \sqrt{r}$ :

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

ce qui a permis de faire monter efficacement la capacité des adaptateurs.  
Le problème de l'extension de la fenêtre de contexte a été résolu par **LongLoRA** (Chen et al., septembre 2023 / ICLR 2024). Pour contourner la complexité quadratique $O(n^2)$ à l'entraînement, la méthode a introduit l'**attention parcimonieuse décalée ($\text{S}^2\text{-Attn}$)** : les têtes sont divisées en deux moitiés, dans la seconde moitié les tokens sont décalés d'un demi-groupe et l'attention est calculée localement à l'intérieur des groupes (par analogie avec Swin Transformer), assurant un flux d'information de bout en bout. À l'inférence, le modèle revient à l'attention complète standard (compatible avec FlashAttention-2). Les auteurs ont mis en évidence la nécessité de dégeler les couches de plongement (<2 % des paramètres) et de normalisation (≤0,004 %). À 65 536 tokens, la part des FLOPs consacrée à l'attention est tombée de 72,2 % à 39,4 %, et sur un seul nœud 8×A100 le contexte de LLaMA2-7B a été étendu à 100 000 tokens (perplexité PG-19 de 2,48–2,50 contre 2,98–3,73 pour LoRA standard).  
Dans le domaine de l'alignement, **DPO** (*Direct Preference Optimization*, Rafailov et al., mai 2023) a opéré une révolution en supprimant le modèle de récompense et la boucle PPO. De la maximisation de la récompense régularisée par KL découle une expression analytique fermée de la politique optimale :

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

La substitution dans le modèle de Bradley–Terry simplifie la fonction de partition $Z(x)$ et fournit une fonction de perte de classification directe sur les paires $(y_w, y_l)$ :

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

D'après la synthèse des réplications industrielles, DPO approche la qualité de PPO à 0,3 point près sur MT-Bench pour un coût de calcul environ 10 fois moindre.  
Enfin, pour combiner des modèles et adaptateurs entraînés indépendamment sans interférence de bruit ni conflit de signes, sont sortis **TIES-Merging** (Yadav et al., NeurIPS 2023) et **DARE** (Yu et al., 2023). Opérant sur des vecteurs de tâche $\tau_t = \theta_t - \theta_{\text{init}}$, TIES-Merging exécute trois étapes : (1) **Trim** — mise à zéro des paramètres les plus faibles en valeur absolue en conservant une fraction $k\%$ (donnant $\hat{\tau}_t$) ; (2) **Elect Sign** — élection du signe dominant selon l'amplitude cumulée $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$ ; (3) **Disjoint Merge** — moyenne uniquement des valeurs non nulles $\hat{\tau}_t^p$ concordant avec le signe élu, avec poids final $\theta_m = \theta_{\text{init}} + \lambda \tau_m$. **DARE** (*Drop And REscale*) met d'abord aléatoirement à zéro une fraction $p$ des poids delta et remet à l'échelle les éléments restants par $\frac{1}{1-p}$, préservant l'espérance mathématique et atténuant les collisions mutuelles (l'hybride **DARE-TIES** est devenu le standard dans MergeKit et PEFT).

## **2024 : Décomposition des poids (DoRA), initialisation spectrale (PiSSA/OLoRA), projection de gradients (GaLore) et RL sans critique**

En 2024, les enjeux centraux sont devenus la résorption de l'écart de dynamique d'apprentissage entre PEFT et affinage complet, l'accélération de la convergence par une initialisation mathématiquement fondée, l'optimisation de rang plein sur GPU grand public et l'abandon des lourds modèles critiques.

### **DoRA : décomposition des poids en amplitude et direction (Liu et al., ICML 2024 Oral)**

Dans **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, présentation Oral à ICML 2024 — 1,5 % de sélection), les chercheurs de NVIDIA Research ont mis au jour la cause profonde de la divergence entre les dynamiques de LoRA et de l'affinage complet. En décomposant la matrice de poids $W \in \mathbb{R}^{d \times k}$ en un vecteur d'amplitudes $m \in \mathbb{R}^{1 \times k}$ et une composante directionnelle $V \in \mathbb{R}^{d \times k}$, ils ont établi que dans l'affinage complet les variations d'amplitude et de direction présentent une **corrélation négative** (le réseau peut ajuster finement la direction sans modifier brutalement la norme), alors que dans LoRA classique elles sont liées par une **corrélation positive**, ce qui bride la précision de l'ajustement.  
DoRA découple explicitement ces deux degrés de liberté :

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

où $\|\cdot\|_c$ désigne la norme vectorielle $L_2$ par colonne, $m$ est initialisé à $\|W_0\|_c$ et entraîné directement (n'ajoutant qu'environ 0,01 % de paramètres), tandis que LoRA ne gère que le décalage directionnel. Pour ne pas surcharger la mémoire par le graphe de rétropropagation à travers la norme du dénominateur, $C = \|V'\|_c$ est détaché du graphe de gradient (*gradient detachment*) sans perte notable de précision. Après l'entraînement, $W'$ se replie en une matrice unique avec une latence nulle à l'inférence.  
Sur huit benchmarks de raisonnement de sens commun (*Commonsense Reasoning*), DoRA a surpassé LoRA sur toute la famille LLaMA : +3,7 pts sur LLaMA-7B (78,4 % contre 74,7 %), +1,0 pt sur LLaMA-13B (81,5 % contre 80,5 %), +2,1 pts sur LLaMA2-7B (79,7 % contre 77,6 %) et +4,4 pts sur LLaMA3-8B (85,2 % contre 80,8 %). Le gain est particulièrement marqué aux très faibles rangs : à $r = 4$, DoRA maintient 61,89 % de précision contre 39,49 % pour LoRA, et à $r = 8$, 77,96 % contre 40,74 %. L'association de DoRA à une base quantifiée en 4 bits (**QDoRA**) a permis de dépasser QLoRA sur matériel contraint.

### **LoRA+ : asymétrie des taux d'apprentissage (Hayou et al., ICML 2024)**

L'analyse de LoRA dans le cadre de la théorie de la largeur infinie ($\mu\text{P}$, *Tensor Programs* ; Hayou et al., février 2024) a montré qu'en raison des dimensions transposées de $A \in \mathbb{R}^{r \times n}$ et $B \in \mathbb{R}^{n \times r}$, un taux d'apprentissage unique $\eta_A = \eta_B$ conduit à une dynamique d'apprentissage des caractéristiques sous-optimale dans les réseaux larges. Pour maintenir des mises à jour de caractéristiques d'ordre $\Theta(1)$ lorsque $n \to \infty$, une mise à l'échelle asymétrique s'impose :

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

En pratique, le choix d'un facteur fixe $\lambda > 1$ (de l'ordre de 16 dans les configurations typiques de LLM) accélère la convergence jusqu'à 2× et améliore la précision de 1–2 % sans aucun surcoût en mémoire ou en calcul.

### **Initialisation spectrale et bases alternatives : PiSSA, OLoRA, EVA, IR-QLoRA et FourierFT**

En 2024, plusieurs travaux ont montré simultanément que le remplacement de l'initialisation aléatoire de $(A, B)$ par une décomposition structurelle de la matrice de base ou des activations accélère nettement la convergence. **PiSSA** (*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024) effectue une SVD rapide de $W = U \Sigma V^\top$, plaçant les $r$ principales composantes singulières dans les matrices entraînables $B$ et $A$, et la « queue » dans le résidu gelé $W^{\text{res}}$ :

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

Ce schéma permet d'adapter dès le premier pas les directions principales des poids de base. Dans la variante 4 bits **QPiSSA**, c'est précisément le résidu $W^{\text{res}}$ qui est quantifié en NF4, réduisant l'erreur de quantification de 19–20 % en moyenne (et jusqu'à 49 % sur les projections de clés de LLaMA-3-70B), et portant la précision de LLaMA-3-70B sur GSM8K de 81,73 % (QLoRA) à 86,05 %. La méthode voisine **OLoRA** (Büyükakyüz, juin 2024) remplace la SVD par une factorisation QR réduite rapide $W = QR$ ($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$), améliorant le conditionnement des gradients pour un coût initial unique minimal.  
Dans la classe de l'adaptation tenant compte de la quantification en 2024, aux côtés de LoftQ et QA-LoRA, la méthode **IR-QLoRA** (Qin et al., 2024) s'est distinguée en minimisant les pertes d'information lors de la quantification 4 bits par préservation de l'entropie et des statistiques de distribution des poids conjointement aux adaptateurs de faible rang. L'initialisation dépendante des données a été développée par **EVA** (Paischer et al., 2024 — SVD des activations d'entrée avec allocation des rangs selon la variance expliquée) et **CorDA** (Yang et al., 2024 — modes d'adaptation accélérée IPM et de préservation des connaissances KPM). Hors produit matriciel, **FourierFT** (Gao et al., ICML 2024 — apprentissage de coefficients parcimonieux de TFD 2D, surpassant LoRA sur LLaMA2-7B avec 0,064M de paramètres au lieu de 33,5M) et **RED** (*Representation Editing* — mise à l'échelle et décalage directs des vecteurs cachés $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$) ont ouvert de nouvelles voies.

### **GaLore et Q-GaLore : entraînement de rang plein par projection des gradients (Zhao et al., ICML 2024)**

**GaLore** (*Gradient Low-Rank Projection*, Zhao et al., mars 2024) a déplacé l'approximation de faible rang des poids vers les *gradients*, montrant que la matrice des gradients $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$) devient de faible rang au cours de l'entraînement. Tous les $T$ pas, un projecteur orthogonal $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$ est calculé via la SVD du gradient, puis les moments Adam $(M_t, V_t)$ sont entretenus dans l'espace compact $\mathbb{R}^{r \times n}$, et le pas final est reprojeté dans l'espace complet des poids :

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

Comme le sous-espace $P_t$ bascule périodiquement, la mise à jour cumulée de $W$ reste de rang plein. La mémoire totale pour les poids et les états de l'optimiseur s'élève à $(mn + mr + 2nr)$ contre $(mn + 3mr + 3nr)$ pour LoRA. Combiné à Adam 8 bits et à une mise à jour couche par couche, **8-bit GaLore** a réduit la VRAM de pré-entraînement de LLaMA-7B sur C4 de 58 Go à 22,0 Go (−63,3 % de mémoire totale et −82,5 % de mémoire d'optimiseur), faisant tenir l'entraînement de rang plein d'un modèle 7B sur une seule RTX 4090 grand public (24 Go) avec une perplexité de validation d'environ 14,6–15 sur 20 milliards de tokens. Son prolongement quantifié **Q-GaLore** (projection INT4 et adaptation du rang par couche) a permis d'entraîner LLaMA-7B à partir de zéro sur une seule RTX 4060 Ti (16 Go).

### **RL sans critique et alignement sans modèle de référence : GRPO, RLOO, ORPO, SimPO et KTO**

En 2024 s'est opéré un abandon systémique du schéma coûteux PPO-RLHF dans deux directions. En RL en ligne, l'article **DeepSeekMath** (Shao et al., février 2024) a introduit **GRPO** (*Group Relative Policy Optimization*), supprimant totalement le modèle critique et économisant environ 40 % de mémoire GPU. Pour chaque requête $q$, un groupe de $G$ réponses $\{o_1, \dots, o_G\}$ dotées de récompenses $\{r_1, \dots, r_G\}$ est généré depuis l'ancienne politique $\pi_{\theta_{\text{old}}}$, et l'avantage de chaque token de la réponse $o_i$ est défini par standardisation intragroupe :

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

La fonction objectif de GRPO associe le substitut écrêté de PPO à un estimateur non biaisé et garanti positif de la divergence KL sur les tokens échantillonnés :

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

où $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ et $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$. L'algorithme apparenté **RLOO** (*REINFORCE Leave-One-Out*, Ahmadian et al., 2024) estime l'avantage via une ligne de base glissante des $G-1$ autres générations du groupe : $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
En alignement hors ligne, trois nouvelles méthodes ont supprimé la nécessité de conserver un modèle de référence $\pi_{\text{ref}}$ et atténué le biais de longueur propre à DPO. **ORPO** (Hong et al., EMNLP 2024) a fusionné SFT et alignement en une fonction de perte monolithique unique via le rapport des cotes $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$ :

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Le modèle Mistral-ORPO-$\beta$ (7B) a atteint 12,20 % sur AlpacaEval 2.0 et 7,32 sur MT-Bench en une seule étape. **SimPO** (Meng et al., NeurIPS 2024) a défini la récompense implicite comme la log-probabilité *moyennée par la longueur* avec une marge cible $\gamma > 0$ :

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
Sur Gemma-2-9B-it, une seule itération de SimPO a fait grimper le taux de victoire contrôlé en longueur sur AlpacaEval 2.0 de 51,1 % à 74,6 % avec des réponses plus concises. Parallèlement, **KTO** (Ethayarajh et al., 2024) a adapté la théorie des perspectives de Kahneman–Tversky pour l'entraînement sur signaux binaires non appariés (« bon » / « mauvais »).

### **Composition de compétences : LoRA Soups (CAT) et MoE-LoRA**

Pour surmonter l'« effet de balançoire » dans l'entraînement multitâche, la composition modulaire d'adaptateurs s'est imposée en 2024. L'étude **LoRA Soups** (Prabhakar et al., octobre 2024) a introduit la concaténation apprise couche par couche **CAT** ($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$), où les coefficients $\alpha_i^{(\ell)}$ sont ajustés en une époque sur une tranche de calibration (5 % des jeux d'entraînement) avec adaptateurs gelés, supprimant le bruit croisé $B_i A_j$. Les auteurs ont toutefois souligné une limite : les expériences couvraient la composition binaire de deux compétences, et lors d'un test de robustesse sur trois formats de prompts, le mélange classique des données (DATA-MIX) surpassait encore les méthodes de fusion. Dans la branche dynamique, **MoELoRA** et **HydraLoRA** (Tian et al., 2024) ont combiné une matrice de compression partagée $A$ avec plusieurs matrices d'expansion spécialisées $B_i$ commutées par un routeur entraînable.

## **2025 : L'ère du raisonnement RLVR (DeepSeek-R1, DAPO), « LoRA Without Regret » et évolution des prompts (GEPA)**

En 2025 s'est consolidé le basculement d'un SFT imitatif (qui mémorise principalement les motifs du jeu d'entraînement) vers l'apprentissage par renforcement sur récompenses vérifiables (**RLVR** — *Reinforcement Learning with Verifiable Rewards*), garantissant le transfert des capacités de raisonnement.

### **DeepSeek-R1 et DAPO : stabilisation de l'affinage par RL à grande échelle**

En janvier 2025, la sortie de **DeepSeek-R1** (arXiv:2501.12948) a démontré que l'application de GRPO avec des vérificateurs déterministes (vérification d'expressions mathématiques, tests unitaires de code, validation de schémas formels) hisse la précision aux olympiades mathématiques AIME de 15,6 % à 71,0 %, induisant l'auto-vérification et la révision des conclusions intermédiaires.  
Lors des reproductions ouvertes de cette recette sur Qwen2.5-32B, le GRPO naïf butait sur un plafond de 30 points sur AIME 2024 contre 47 pour DeepSeek-R1-Zero-Qwen-32B. En mars 2025, l'équipe de ByteDance Seed et de l'Université Tsinghua a présenté **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025), localisant quatre causes d'échec et proposant leurs correctifs précis :

> 1. **Écrêtage asymétrique (Clip-Higher).** Avec un $\varepsilon = 0,2$ symétrique, un token confiant de probabilité 0,9 peut monter à 1,08 (la borne supérieure ne se déclenche jamais), alors qu'un token exploratoire rare de probabilité 0,01 est écrêté dès 0,012, provoquant un effondrement de l'entropie. La séparation des seuils à $\varepsilon_{\text{low}} = 0,2$ et $\varepsilon_{\text{high}} = 0,28$ maintient l'entropie de génération autour de 0,4 et préserve la diversité d'exploration.  
> 2. **Échantillonnage dynamique (Dynamic Sampling).** Si toutes les $G$ réponses d'un groupe s'avèrent exactes ou toutes fausses, la variance des récompenses est nulle ($\hat{A}_{i,t} = 0$) et le gradient disparaît. DAPO ré-échantillonne le lot jusqu'à satisfaire la condition de non-dégénérescence de chaque groupe :
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Fonction de perte au niveau du token (Token-Level Loss).** Moyenner la perte d'abord au sein de chaque réponse ($\frac{1}{|o_i|}$) puis sur le groupe ($\frac{1}{G}$) dans GRPO dilue le poids des tokens des longues chaînes de raisonnement et favorise l'inflation des réponses erronées. DAPO moyenne la perte uniformément sur tous les tokens du groupe et désactive la pénalité KL :
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **Pénalité douce pour réponses trop longues (Overlong Reward Shaping).** Couper brutalement la génération à la limite $L_{\max}$ avec une récompense de $-1$ injecte du bruit dans les gradients. Une zone tampon linéaire $L_{\text{cache}}$ est introduite (dans les expériences, $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$) :
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

L'activation séquentielle de ces mécanismes a porté le score de Qwen2.5-32B sur AIME 2024 de 30 à 50 points (dépassant les 47 points de DeepSeek-R1-Zero-Qwen-32B deux fois plus vite en nombre de pas), même si les analystes notent que l'ablation initiale portait sur un seul benchmark et un seul modèle de base sans estimation de variance entre graines. Néanmoins, dès 2026, `loss_type="dapo"` est devenu le mode par défaut dans `GRPOTrainer` de la bibliothèque Hugging Face TRL.

### **« LoRA Without Regret » (Schulman & Thinking Machines Lab, septembre 2025)**

En 2024, l'étude « LoRA Learns Less and Forgets Less » (Biderman et al.) constatait un retard de LoRA face à l'affinage complet en mathématiques et en code (où le FFT engendre des perturbations d'un rang 10 à 100 fois plus élevé). Cependant, en septembre 2025, le travail de John Schulman et Thinking Machines Lab **« LoRA Without Regret »** a révisé ce consensus pour l'ère du post-entraînement. Il a établi que sous l'algorithme GRPO sur des tâches mathématiques (MATH, GSM8K), même une **LoRA de rang $r = 1$** atteint la parité avec l'affinage complet. Dans une réplication indépendante (blog Orchestra Research, fin 2025 – janvier 2026), la LoRA de rang 1 a atteint 56 % de précision au 50e pas (se stabilisant autour de 52 %) avec 100 % de respect du format, alors que l'affinage complet à taux d'apprentissage élevé s'effondrait à 0 % et à taux faible déclinait d'un pic de 43,8 % à 33,3 %. La recette pratique décisive a consisté à abandonner l'adaptation des seules couches d'attention au profit de **toutes les couches linéaires** (`target_modules="all-linear"`, MLP inclus) avec un taux d'apprentissage relevé. D'après les études de cas d'ingénierie de l'écosystème NVIDIA NeMo, en décembre 2025 l'équipe Mind Lab a ainsi passé à l'échelle GRPO avec LoRA sur un modèle de 1 billion de paramètres sur 64 GPU H800.

### **Adaptateurs de haut rang, co-conception système et évolution des prompts (GEPA)**

Trois vecteurs technologiques supplémentaires ont pris corps en 2025. Premièrement, les méthodes dépassant le plafond de faible rang sans inflation paramétrique : **HiRA** (Huang et al., ICLR 2025) a exploité le produit d'Hadamard élément par élément pour générer des mises à jour de haut rang, atteignant 81,42 % sur LLaMA2-7B contre 79,69 % pour DoRA et 77,61 % pour LoRA ; **RoRA** (2025) a stabilisé les gradients jusqu'au rang $r = 128$, portant LLaMA3-8B à 87,3 % et devançant LoRA de +5,7 pts sur Sheared-LLaMA-1.3B élagué ; **ElaLoRA** (Chang et al., 2025) a uni élagage et expansion dynamique des rangs ; **LoRAM** (NeurIPS 2025 Spotlight) a remplacé la coûteuse SVD de PiSSA par des bases déterministes de transformée en sinus discrète (DST).  
Deuxièmement, l'optimisation système et algorithmique : **LoRAFusion** (septembre 2025) a optimisé le parallélisme de pipeline et la fusion de noyaux pour LoRA ; **QRPO** (NeurIPS 2025) a ramené l'entraînement sur récompenses absolues à une régression hors ligne dotée d'une fonction de partition analytique $Z_q(x) = \beta(\exp(1/\beta) - 1)$ ; et **LoRA on the Go (LoGo)** (novembre 2025) a réalisé la sélection dynamique $\text{top-}k$ d'adaptateurs à la volée sans entraîner de routeur, d'après les normes et l'entropie des activations. Troisièmement, une percée en adaptation non paramétrique : l'algorithme **GEPA** (*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026) a combiné réflexion linguistique sur les traces d'erreur et sélection de Pareto d'un vivier de candidats, surpassant GRPO de 6–19 pts (jusqu'à 20 %) tout en utilisant jusqu'à 35× moins de générations (*rollouts*) sur des tâches multi-étapes (HotpotQA, HoVer, PUPA).

## **2026–2027 : FP4 natif (NVFP4/MXFP4), co-conception du cache KV, filtrage économique et affinage local**

Fin 2026, à l'orée de 2027, l'affinage s'est structuré en une pile matérielle-logicielle verticale où formats numériques, noyaux d'attention, gestion du cache KV et compilation des prompts sont conçus conjointement.

### **Format 4 bits natif : NVFP4 contre MXFP4 et QAT/QAD aligné sur le déploiement**

La transition matérielle majeure de 2025–2027 a été le remplacement de la déquantification logicielle de QLoRA (NF4 → BF16) par un **calcul W4A4 natif** sur les accélérateurs NVIDIA Blackwell (B200/B300), NVIDIA Rubin (les spécifications constructeur mentionnent jusqu'à 35 PFLOPS en entraînement et 50 PFLOPS en inférence en NVFP4, 288 Go de HBM4 avec bande passante annoncée jusqu'à 22 To/s et estimations sectorielles d'environ 20 To/s pour les premiers lots ; livraisons aux hyperscalers dès le 2e semestre 2026, location cloud de masse en 2027) et AMD Instinct MI355X / MI455X (432 Go HBM4).  
Les deux formats industriels codent les éléments individuels en E2M1 4 bits (1 bit de signe, 2 bits d'exposant, 1 bit de mantisse — exactement 16 niveaux $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$), mais se distinguent par la granularité de la mise à l'échelle par blocs :

> * **NVFP4 (NVIDIA) :** schéma à deux niveaux — une échelle E4M3 8 bits pour 16 poids plus une échelle globale FP32 : $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$, soit une largeur effective de 4 + 8/16 = 4,50 bits/poids. D'après les benchmarks constructeur (NVIDIA Transformer Engine sur B300, formes d'un modèle 5B), NVFP4 accélère un pas complet d'entraînement d'un facteur 2,03× par rapport à BF16 (et la multiplication GEMM pure d'un facteur 3,55×).  
> * **MXFP4 (Open Compute Project / AMD / OpenAI) :** échelle en puissance de deux E8M0 à un niveau ($\hat{W}_i = 2^{p_b} \cdot C_i$) par bloc de 32 poids — 4 + 8/32 = 4,25 bits/poids. C'est en MXFP4 que sont quantifiés les experts du modèle MoE ouvert d'OpenAI gpt-oss-120b (117B au total, 5,1B actifs) pour tenir dans 80 Go de VRAM. Dans la soumission AMD à MLPerf Training v6.1 (MI355X, recette ALTO et noyaux FlyDSL), les poids gelés de la base sont quantifiés en MXFP4 une seule fois au chargement, tandis que la branche LoRA s'exécute directement dans l'**épilogue du noyau GEMM**, éliminant les écritures intermédiaires en HBM et accélérant l'entraînement de Llama 3.1 8B de 1,19× (de 86,84 à 72,94 min).

Pour éliminer la chute de précision lors du déploiement de poids et d'activations 4 bits s'est développée en 2026 la classe **Deployment-Aligned QAT/QAD/QARL** (cadriciel **QATFactory**, 2026). L'émulation de l'arithmétique cible NVFP4/MXFP4/`Q4_K` autorise la distillation (QAD) et le RL tenant compte de la quantification (QARL) même sur H100 dépourvues de cœurs FP4 matériels, avec export direct vers vLLM, SGLang et llama.cpp. Sur Qwen3.5-9B, QAD a porté la précision moyenne de 65,4 % (meilleur PTQ) à 68,9 % sous NVFP4 et de 56,4 % à 66,0 % sous MXFP4, tandis que NVFP4 QARL a apporté +2,7 pts de précision et une accélération de 1,23× face au RL en BF16 suivi de PTQ (bien que les auteurs relèvent qu'une LoRA de rang 16, tout en réduisant la mémoire de 2,9×, ne comble pas totalement l'écart avec le QAD sur tous les paramètres). Pour réduire l'erreur de quantification, la méthode **FlipQuant** (2026) a comblé 42,5 % de l'écart de perplexité entre NVFP4 et BF16 contre 13,3 % pour FourOverSix.

### **Nouvelle vague de PEFT expressif et débat scientifique de 2026**

Les recherches de 2026 réexaminent activement la contrainte même de faible rang. **WaveFT** et **SHiRA** (ICLR 2026) entraînent un ensemble parcimonieux de $p$ coordonnées aléatoires dans le domaine en ondelettes de la mise à jour ($\Delta W = \mathcal{W}^{-1}(C)$), s'appuyant sur un lemme asymptotique démontré : une matrice aléatoire parcimonieuse $n \times n$ comportant $p = n(\ln n + c_n)$ éléments non nuls lorsque $c_n \to \infty$ possède un **rang plein** avec une probabilité tendant vers 1, sans aucune latence d'inférence après addition. **LR-LoRA** (2026) applique une non-linéarité entraînable $\phi(BA)$ sur une base de fonctions sinc décalées directement au produit $BA$ (n'ajoutant que 0,5–1,0 % de surcoût par pas et 0 % à l'inférence après fusion), atteignant sur LLaMA3-8B (170k) 88,22 % contre 87,05 % pour ElaLoRA, 85,88 % pour AdaLoRA et 85,24 % pour LoRA. La synthèse *Findings of EMNLP 2026* (Ploner & Akbik) a unifié les rangs variables en quatre classes (croissance, élagage, réallocation, préallocation), tandis que **GDPO** (janvier 2026) a introduit une normalisation séparée de récompenses hétérogènes pour stabiliser le RL multi-objectifs.  
Un contrepoids important à cette course à la complexité a été l'article critique de mai 2026 **« Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning »**. Ses auteurs ont montré que LoRA est extrêmement sensible au taux d'apprentissage et qu'avec un réglage soigneux des hyperparamètres, la LoRA de base reproduit ou surpasse les résultats de la plupart des nouvelles variantes ; le retard de standardisation des benchmarks par rapport au flux de publications a également été souligné par la revue IJSRT (2026). La conclusion pratique pour 2027 est sobre et rigoureuse : la base demeure une LoRA/DoRA `all-linear` correctement réglée, et les variantes spécialisées ne sont activées qu'en cas de plateau avéré sur validation.

### **Contexte ultra-long, co-conception avec le cache KV et filtrage économique (2026–2027)**

Sur les contextes de 100K–1M tokens, la mémoire des activations et le cache KV sont devenus les principaux facteurs limitants. D'après les bilans sectoriels, la version d'Unsloth (mars 2026) dotée de RL en FP8 a permis de lancer GRPO sur Qwen3-8B à 110K tokens de contexte sur une seule H100 (80 Go) et QLoRA sur gpt-oss jusqu'à 380K tokens sur une seule B200 (192 Go). À la jonction du PEFT et de la compression du cache KV (KVzip, ChunkKV, DynSplit-KV) sont apparues des architectures hybrides : **PatchKV** (2026) compense les pertes d'une compression agressive du cache KV par un correctif contextuel analytique appliqué aux poids MLP lors du *prefill* (vérifié jusqu'à 170K tokens sur SCBench) ; **Multi-LoRA Shared-A KV Caching** (2026) permet à des systèmes multi-agents munis d'adaptateurs distincts de partager un cache KV commun grâce à une matrice de compression partagée $A$ ; et des moteurs tels que SGLang (feuille de route Q1 2026) et FastLibra ont unifié l'échange à chaud d'adaptateurs LoRA (couches MoE comprises) avec la gestion des blocs de cache KV.  
Parallèlement s'est opéré un filtrage économique rigoureux des cas d'usage du PEFT. L'industrie a renoncé à charger de nouveaux faits dans les poids via LoRA au profit du RAG et des outils d'agents (dans une expérience sur 48 rectifications contrefactuelles, le RAG avec ré-indexation instantanée a atteint 95,8 % de précision et un agent doté d'outils 91,7 %). Deux corpus indépendants de données de 2026 tracent toutefois la frontière exacte entre évolution des prompts et affinage des poids :

> * **Sur tâches ciblées avec petits modèles (Qwen3 0,6B–4B) :** un benchmark contrôlé sur 17 tâches (OpenReview, 2026) a montré que l'apprentissage en contexte (ICL) sature à 25–50 exemples, et qu'au-delà d'environ 50 exemples étiquetés, une LoRA fusionnée surpasse tant l'ICL que GEPA (sans chaîne de raisonnement) en précision et en coût total de possession ($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$), gagnant jusqu'à +66,6 pts en édition de texte et masquage de données personnelles (PII). De même, dans une étude sectorielle de Highlighter.ai (2025) sur classifieurs fermés, Qwen2.5-7B affiné a atteint 88 % de précision contre 31 % pour un modèle frontière simplement prompté.  
> * **Sur tâches agentiques multi-étapes et trafic moyen :** les estimations sectorielles (LLM-Stats, 2026) montrent que, grâce à la mise en cache des préfixes par les fournisseurs, le seuil de rentabilité d'un affinage propriétaire s'est déplacé de 10 000 à 50 000–100 000 requêtes par jour. En 2026–2027, la norme est ainsi devenue la cascade hybride **BetterTogether** : schéma déclaratif DSPy → évolution de prompts GEPA/MIPROv2 (ou réflexion linéaire NPO) → mise en cache des préfixes → distillation/SFT d'un modèle compact (3B–14B) → RLVR (GRPO/DAPO) → ré-optimisation du prompt sur les nouveaux poids (+2–5 pts, tandis que l'optimisation conjointe discrète-continue **MetaTuner 2026** devance encore BetterTogether séquentiel de 10–17 %). Les cas industriels du dossier NVIDIA NeMo confirment cette économie : CodeRabbit (août 2026) a entraîné un routeur de revue de code via LoRA SFT de rang 8 + GRPO en moins de 3 heures et 100 \$ (accord passé de 75,8 % à 80,7 % pour un coût d'inférence divisé par deux), et Atlassian (novembre 2026) a affiné Nemotron 3 Nano 4B (SFT+DPO en 5 heures sur 1×H200), faisant passer le F1 de modération de 0,66 à 0,81 et réduisant la latence de 740 à 350 ms.

### **Affinage local et fédéré en périphérie (On-Device / Federated PEFT)**

La flambée des prix de détail des GPU grand public discrets en 2026 (selon les revues matérielles d'octobre 2026, une RTX 5090 au prix conseillé de 1 999 \$ se vendait aux États-Unis à partir de 4 300 \$) a accéléré la migration de l'affinage local vers les systèmes à **mémoire unifiée** : Apple Mac Studio sur M5 Ultra (jusqu'à 512 Go à 1,2 To/s), NVIDIA DGX Spark et mini-PC sur Ryzen AI Max+ 395 (128 Go à 273 et 256 Go/s respectivement). Le moteur **Apple MLX** (`mlx_lm.lora`) prend en charge nativement LoRA, DoRA et QLoRA automatique sur points de sauvegarde 4 bits, permettant d'entraîner des adaptateurs personnels localement sans expédier les données vers des clouds externes. En environnement distribué et médical, cette trajectoire est complétée par les protocoles de PEFT fédéré — **Per-FedLoRA** (séparation hiérarchique des représentations en cas d'hétérogénéité inter-tâches) et **FedMed-LoRA** (doubles branches LoRA pour l'adaptation médicale respectueuse de la confidentialité).

## **Annexe A : Tableaux récapitulatifs des benchmarks**

Ci-dessous sont regroupées les mesures empiriques vérifiées issues des publications scientifiques primaires et des comparaisons reproduites (2021–2026). Un tiret (« — ») indique que cette métrique était absente du protocole original du tableau.

### **Tableau A1. Compréhension du langage naturel (GLUE) : DeBERTaV3-base et RoBERTa-base**

*Sources : protocoles AdaLoRA / IncreLoRA / PRILoRA / PiSSA sur DeBERTaV3-base (moyenne sur 3–5 exécutions) ; comparaison GaLore vs LoRA sur RoBERTa-base. Pour CoLA figure la corrélation de Matthews, pour STS-B la corrélation de Pearson/Spearman, pour les autres tâches la précision (%).*

| Modèle de base | Méthode | Paramètres / Mémoire | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | Moyenne (Avg) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Affinage complet | 184M | 89,90 | 95,63 | 69,19 | 92,40 | 94,03 | 83,75 | 89,46 | 91,60 | **88,25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1,22M | 90,13 | 95,53 | 68,64 | 91,91 | 94,11 | 84,48 | 89,95 | 91,48 | **88,28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1,18M | 90,33 | 95,61 | 68,77 | 92,04 | 94,29 | 85,20 | 89,46 | 91,54 | **88,41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1,33M | 90,65 | 94,95 | 69,82 | 91,99 | 93,87 | 85,20 | 89,95 | 91,60 | **88,50** |
| **DeBERTaV3-base** | AdaLoRA | 1,27M | 90,76 | 96,10 | 71,45 | 92,23 | 94,55 | 88,09 | 90,69 | 91,84 | **89,46** |
| **DeBERTaV3-base** | IncreLoRA | 1,33M | 90,93 | 96,21 | 71,82 | 92,25 | 94,45 | 88,21 | 91,01 | 91,93 | **89,61** |
| **DeBERTaV3-base** | PiSSA | compar. | — | — | — | — | — | — | — | — | **89,83** |
| **DeBERTaV3-base** | PRILoRA | 1,33M | 90,75 | 96,21 | 72,79 | 92,45 | 94,44 | 89,05 | 92,49 | 91,92 | **90,01** |
| **RoBERTa-base** | Affinage complet | 747M (mémoire) | 87,18 | 94,57 | 62,24 | 92,28 | 92,33 | 79,42 | 91,30 | 90,92 | **86,28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (mémoire) | 86,82 | 92,89 | 61,38 | 91,29 | 92,18 | 78,70 | 91,07 | 90,57 | **85,61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (mémoire) | 87,00 | 94,04 | 60,35 | 91,06 | 92,24 | 79,42 | 92,25 | 90,73 | **85,89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (mémoire) | 86,94 | 93,46 | 61,83 | 91,22 | 92,25 | 79,06 | 91,90 | 90,80 | **85,93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (mémoire) | 87,17 | 94,38 | 60,06 | 91,11 | 92,20 | 79,78 | 92,01 | 90,82 | **85,94** |

### **Tableau A2. Échelle GPT-3 175B, quantification QLoRA (4 bits) et quantification extrême 2 bits (LoftQ)**

*Sources : GPT-3 175B ; QLoRA MMLU 5-shot (moyenne sur LLaMA 7B–65B sur Alpaca et FLAN v2) ; NF2 2 bits LoftQ vs QLoRA sur DeBERTaV3-base.*

| Expérience et modèle | Méthode | Paramètres entraînables / Largeur binaire | Métrique clé 1 | Métrique clé 2 | Métrique clé 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Affinage complet | 175B (100 %) | WikiSQL : 73,8 % | MNLI-m : 89,5 % | VRAM : 1,2 To |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14,2M | WikiSQL : 71,3 % | MNLI-m : — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3,2M / 20,2M | WikiSQL : 63,1 % / 70,1 % | MNLI-m : 88,6 % / 89,5 % | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40,1M | WikiSQL : 73,2 % | MNLI-m : 91,5 % | +latence inférence |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4,7M (0,003 %)** | **WikiSQL : 73,4 %** | **MNLI-m : 91,7 %** | **VRAM : 350 Go (checkpoint 35 Mo)** |
| **LLaMA 7B–65B** (moyenne MMLU) | LoRA (base BF16) | base 16 bits | MMLU 5-shot : 53,0 % | VRAM 65B : >780 Go (FFT) | — |
| **LLaMA 7B–65B** (moyenne MMLU) | QLoRA (base FP4) | FP4 4 bits | MMLU 5-shot : 52,2 % | — | — |
| **LLaMA 7B–65B** (moyenne MMLU) | **QLoRA (NF4 + DQ)** | **4,127 bits/poids** | **MMLU 5-shot : 53,1 %** | **VRAM 65B : <48 Go** | **Guanaco 65B : 99,3 % ChatGPT** |
| **DeBERTaV3-base** (NF2 2 bits) | Affinage complet | 16 bits (100 %) | MNLI-m/mm : 90,5/90,6 | CoLA : 69,2 | SQuAD F1 : 92,8 |
| **DeBERTaV3-base** (NF2 2 bits) | QLoRA ($r = 16 / r = 32$) | NF2 2 bits | MNLI-m : 76,5 / 79,9 | CoLA : diverge (N.A.) | SQuAD F1 : 77,6 / 80,2 |
| **DeBERTaV3-base** (NF2 2 bits) | **LoftQ ($r = 16 / r = 32$)** | **NF2 2 bits + SVD** | **MNLI-m : 87,3 / 88,0** | **CoLA : 59,1 / 60,5** | **SQuAD F1 : 91,2 / 91,6** |

### **Tableau A3. Benchmark de raisonnement de sens commun (Commonsense Reasoning, 8 jeux de données) sur la famille LLaMA**

*Sources : protocole unifié 170K Commonsense Reasoning issu de DoRA, RoRA et de la comparaison étendue sur LLaMA2-7B de SeMi-LoRA (IJCAI 2026).*

| Modèle | Méthode | Paramètres | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Moyenne (Avg) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (repère) | — | — | 73,1 | 85,4 | 68,5 | 78,5 | 66,1 | 89,8 | 79,9 | 74,8 | **77,0** |
| **LLaMA-7B** | Prefix | 0,11 % | 64,3 | 76,8 | 73,9 | 42,1 | 72,1 | 72,9 | 54,0 | 60,6 | **64,6** |
| **LLaMA-7B** | Series Adapter | 0,99 % | 63,0 | 79,2 | 76,3 | 67,9 | 75,7 | 74,5 | 57,1 | 72,4 | **70,8** |
| **LLaMA-7B** | Parallel Adapter | 3,54 % | 67,9 | 76,4 | 78,8 | 69,8 | 78,9 | 73,7 | 57,3 | 75,2 | **72,2** |
| **LLaMA-7B** | LoRA | 0,83 % | 68,9 | 80,7 | 77,4 | 78,1 | 78,8 | 77,8 | 61,3 | 74,8 | **74,7** |
| **LLaMA-7B** | DoRA | 0,84 % | 69,7 | 83,4 | 78,6 | 87,2 | 81,0 | 81,9 | 66,2 | 79,2 | **78,4** |
| **LLaMA-7B** | RoRA | 0,83 % | 70,8 | 82,3 | 86,9 | 87,7 | 82,8 | 82,9 | 78,6 | 78,6 | **81,3** |
| **LLaMA-13B** | LoRA | 0,67 % | 72,1 | 83,5 | 80,5 | 90,5 | 83,7 | 82,8 | 68,3 | 82,4 | **80,5** |
| **LLaMA-13B** | DoRA | 0,68 % | 72,4 | 84,9 | 81,5 | 92,4 | 84,2 | 84,2 | 69,6 | 82,8 | **81,5** |
| **LLaMA-13B** | RoRA | 0,67 % | 72,8 | 86,3 | 82,1 | 95,2 | 86,3 | 88,4 | 77,3 | 87,6 | **84,5** |
| **LLaMA2-7B** | VeRA ($r = 1024$) | 1M | 59,0 | 78,0 | 76,7 | 48,5 | 76,9 | 77,1 | 59,6 | 72,8 | **68,6** |
| **LLaMA2-7B** | LoRA ($r = 32$) | 56M (0,83 %) | 69,8 | 79,9 | 79,5 | 83,6 | 82,6 | 79,8 | 64,7 | 81,0 | **77,6** |
| **LLaMA2-7B** | MELoRA (32×8) | 56M | 71,9 | 83,0 | 76,1 | 88,4 | 82,7 | 84,5 | 70,5 | 79,2 | **79,5** |
| **LLaMA2-7B** | SeMi-LoRA (8×4) | 14M | 67,8 | 81,2 | 77,8 | 86,6 | 84,1 | 86,1 | 71,8 | 81,2 | **79,6** |
| **LLaMA2-7B** | DoRA ($r = 32$) | 57M (0,84 %) | 71,8 | 83,7 | 76,0 | 89,1 | 82,6 | 83,7 | 68,2 | 82,4 | **79,7** |
| **LLaMA2-7B** | HiRA ($r = 32$) | 56M | 71,2 | 83,4 | 79,5 | 88,1 | 84,0 | 86,7 | 73,8 | 84,6 | **81,4** |
| **LLaMA2-7B** | RoRA | 0,84 % | 75,4 | 87,3 | 79,5 | 92,7 | 86,1 | 87,4 | 71,7 | 85,3 | **83,2** |
| **LLaMA3-8B** | LoRA | 0,70 % | 70,8 | 85,2 | 79,9 | 91,7 | 84,3 | 84,2 | 71,2 | 79,0 | **80,8** |
| **LLaMA3-8B** | DoRA | 0,71 % | 74,6 | 89,3 | 79,9 | 95,5 | 85,6 | 90,5 | 80,4 | 85,8 | **85,2** |
| **LLaMA3-8B** | RoRA | 0,71 % | 76,6 | 91,7 | 82,2 | 97,4 | 87,6 | 92,5 | 82,3 | 87,8 | **87,3** |

### **Tableau A4. Benchmarks 2024–2026 : mathématiques (GSM8K / AIME 2024), adaptateurs non linéaires (LR-LoRA) et 4 bits natif (NVFP4 / MXFP4)**

*Sources : PiSSA / QPiSSA ; LR-LoRA ; DAPO ; QATFactory (NVFP4 / MXFP4).*

| Catégorie et modèle | Méthodes comparées | Résultats clés (précision, %) |
| :---- | :---- | :---- |
| **Mathématiques GSM8K (LLaMA-3-70B, 4-bit)** | QLoRA vs **QPiSSA** | QLoRA : **81,73 %** → QPiSSA : **86,05 %** (+4,32 pts, −20 % d'erreur de quantification) |
| **Mathématiques GSM8K (Gemma-7B, BF16)** | LoRA vs **PiSSA** | LoRA : **74,53 %** → PiSSA : **77,78 %** (+3,25 pts) |
| **Mathématiques GSM8K (LLaMA-2-7B, 4-bit comparaison PiSSA)** | QLoRA vs LoftQ vs **PiSSA** | QLoRA : **39,80 %**, LoftQ : **40,71 %**, PiSSA : **49,13 %** |
| **Olympiade AIME 2024 (Qwen2.5-32B)** | GRPO naïf vs **DAPO** vs R1-Zero | GRPO : **30 %**, +Filter : **36 %**, +Clip-Higher : **38 %**, +SoftLen : **41 %**, +TokenLoss : **42 %**, **DAPO complet : 50 %** (repère DeepSeek-R1-Zero : **47 %**) |
| **Apprentissage de rang (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA : **77,14 / 81,65**, LoRA : **83,09 / 85,24**, AdaLoRA : **83,50 / 85,88**, ElaLoRA : **84,55 / 87,05**, **LR-LoRA : 85,99 / 88,22** |
| **Apprentissage de rang (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA : **78,63 / 81,40**, LoRA : **80,34 / 84,96**, AdaLoRA : **81,45 / 85,35**, ElaLoRA : **82,55 / 86,20**, **LR-LoRA : 83,90 / 87,30** |
| **NVFP4 4 bits natif (Qwen3.5-9B, moy. benchmarks)** | Meilleur PTQ vs **QAD (QATFactory)** | PTQ NVFP4 : **65,4 %** → QAD NVFP4 : **68,9 %** (+3,5 pts) |
| **MXFP4 4 bits natif (Qwen3.5-9B, moy. benchmarks)** | Meilleur PTQ vs **QAD (QATFactory)** | PTQ MXFP4 : **56,4 %** → QAD MXFP4 : **66,0 %** (+9,6 pts) |

### **Tableau A5. Consommation mémoire (VRAM) et efficacité de calcul**

*Sources : calcul de la VRAM statique (poids + gradients + états AdamW en précision mixte) ; LLaMA-7B GaLore ; LongLoRA ; benchmark constructeur NVIDIA Transformer Engine sur B300 ; soumission AMD à MLPerf Training v6.1 (MI355X).*

| Configuration et échelle | Méthode | Mémoire (VRAM) | Vitesse / Accélération | Note |
| :---- | :---- | :---- | :---- | :---- |
| **Modèle 7B** (mémoire statique, hors activations) | Full FT / LoRA / QLoRA (NF4+DQ) | **112,0 / 14,7 / 4,3 Go** | — | Avec activations, QLoRA 8B occupe 10–12 Go (RTX 3090/4090) |
| **Modèle 70B** (mémoire statique, hors activations) | Full FT / LoRA / QLoRA (NF4+DQ) | **1120,0 / 146,7 / 42,8 Go** | — | Tient sur 1× A100/H100 80 Go ou 1× 48 Go (65B) |
| **Pré-entraînement LLaMA-7B C4** (lot 256 tokens) | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58,0 / 46,5 / 22,0 Go** | Rang plein sur 1× RTX 4090 | Économie de −63,3 % de VRAM totale et −82,5 % des états de l'optimiseur |
| **LLaMA2-7B contexte long** (32K–65K tokens) | Vanilla LoRA / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25,6–69,8 Go (vs OOM pour FFT) | Temps : 5,2–52,4 h (vs 39,8–92,5 h) | Part des FLOPs d'attention à 65K tombe de 72,2 % à 39,4 % |
| **NVIDIA B300 (5B GEMM)**, Transformer Engine | BF16 / FP8 (delayed) / **NVFP4** | 4,50 bits/poids (NVFP4) | **1,00× / 1,61× / 2,03×** (pas) | Le GEMM pur en NVFP4 atteint **3,55×** (données constructeur) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | v6.0 base / **MXFP4 + épilogue LoRA FlyDSL** | 4,25 bits/poids (MXFP4) | **86,84 → 72,94 min (1,19×)** | Poids gelés quantifiés une fois ; adaptateur intégré au GEMM |

```mermaid
flowchart LR
    W1["Vague 1 (2018–2022) : Compression paramétrique et RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["Vague 2 (2023–2024) : Barrière VRAM, spectre et DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["Vague 3 (2025–2027) : RLVR, FP4 natif et co-conception — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```

## **Annexe B : Listings des protocoles d'affinage en Python**

Ci-dessous figurent les implémentations reproductibles des principaux protocoles algorithmiques : des mathématiques matricielles pures en PyTorch jusqu'à la pile de production actuelle de 2025–2026 (Hugging Face PEFT, TRL, DSPy et Apple MLX).

### **Listing B1. Noyau mathématique de LoRA, rsLoRA, PiSSA, OLoRA, DoRA et AdaLoRA en PyTorch**

Ce module reproduit les équations clés des chapitres 2021–2024, y compris le détachement du gradient de norme dans DoRA (`detach()`), l'initialisation spectrale PiSSA / factorisation QR OLoRA et la régularisation d'orthogonalité d'AdaLoRA.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """Implémentation unifiée de LoRA, rsLoRA, de l'initialisation PiSSA/OLoRA et de DoRA (avec détachement de la norme)."""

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
            # PiSSA : les composantes singulières principales vont dans (B, A), le reste dans W_res
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA : factorisation QR réduite
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # Initialisation classique de LoRA (application identité au démarrage)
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

        # DoRA : W' = m * (W0 + s*BA) / ||W0 + s*BA||_c (avec dénominateur détaché)
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """Fusion de l'adaptateur en une matrice unique pour une latence nulle à l'inférence."""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """Paramétrisation SVD d'AdaLoRA : Delta W = P @ diag(Lambda) @ Q avec régularisation d'orthogonalité."""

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

### **Listing B2. Protocole de production QDoRA / rsLoRA / LoRA+ et AdaLoRA dans Hugging Face PEFT**

Implémentation du standard actuel (`all-linear` + NF4 4 bits avec double quantification + DoRA/rsLoRA + optimiseur asymétrique LoRA+, ainsi que la configuration AdaLoRA avec l'appel obligatoire à `update_and_allocate`).

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. Configuration QLoRA (NF4 + Double Quantization + calcul BF16)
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

# 2. Configuration QDoRA + rsLoRA sur toutes les couches linéaires (recette « LoRA Without Regret »)
# Sur une base BF16, on peut ajouter init_lora_weights="pissa_niter_4" pour accélérer la convergence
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

# 3. Optimiseur LoRA+ (eta_B = 16 * eta_A) avec AdamW 8 bits paginé
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- Branche alternative : AdaLoRA avec réallocation dynamique du budget de rangs ---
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
# Dans la boucle d'entraînement après optimizer.step(), appeler impérativement :
# peft_model.update_and_allocate(global_step)
```

### **Listing B3. Protocole de projection de gradients de faible rang GaLore (PyTorch)**

Implémentation couche par couche de l'algorithme GaLore : mise à jour périodique du projecteur orthogonal $P_t$ par SVD du gradient et mise à jour des moments Adam $(M_t, V_t)$ dans l'espace comprimé $\mathbb{R}^{r \times n}$.

```python
import torch


class GaLoreAdamStep:
    """Optimiseur GaLore minimal couche par couche pour une matrice de poids W (m <= n)."""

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
            G = G.T  # mise à la forme m <= n

        # 1. Mise à jour périodique du sous-espace par SVD du gradient
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. Projection du gradient dans l'espace compact R_t = P^T @ G_t
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. Pas Adam dans l'espace comprimé (économie de VRAM des états de l'optimiseur)
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. Rétroprojection dans l'espace complet des poids et mise à jour de W
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **Listing B4. Affinage RLVR aux capacités de raisonnement via GRPO / DAPO avec LoRA (Hugging Face TRL)**

Protocole actuel de post-entraînement de 2025–2026 : RL sans critique sur récompenses vérifiables avec fonction de perte au niveau du token `dapo`, écrêtage asymétrique Clip-Higher et adaptateurs de faible rang sur toutes les couches linéaires.

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """Vérificateur de la structure de raisonnement <think>...</think><answer>...</answer>."""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """Vérificateur déterministe de la réponse finale (RLVR)."""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # même les faibles rangs (r=1..16) sont efficaces pour le RLVR pur
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # taille de groupe G
    max_completion_length=2048,
    loss_type="dapo",           # fonction de perte DAPO au niveau du token
    epsilon=0.2,                # borne inférieure d'écrêtage
    epsilon_high=0.28,          # Clip-Higher contre l'effondrement de l'entropie
    beta=0.0,                   # suppression du modèle de référence à la manière de DAPO
    bf16=True,
    use_vllm=True,              # génération accélérée des groupes via vLLM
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

### **Listing B5. Composition d'adaptateurs : protocole DARE + TIES-Merging (PyTorch + PEFT)**

Implémentation de l'algorithme en trois étapes de résolution des conflits de signes (Trim → Elect Sign → Disjoint Merge) avec abandon stochastique DARE et exemple d'appel de production à `add_weighted_adapter`.

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # fraction k% de paramètres conservés (Trim)
    dare_drop_rate: float = 0.0,  # si > 0, applique DARE drop & rescale
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """Implémentation de DARE + TIES-Merging pour une liste de matrices delta Delta W_i = B_i @ A_i."""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # Étape DARE optionnelle : mise à zéro aléatoire d'une fraction p et remise à l'échelle 1/(1-p)
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # Étape 1 (Trim) : conserver les top-k% en valeur absolue, annuler le reste
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # Étape 2 (Elect Sign) : signe dominant selon l'amplitude cumulée
    elected_sign = torch.sign(stacked.sum(dim=0))

    # Étape 3 (Disjoint Merge) : moyenne uniquement sur les éléments non nuls du signe élu
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Appel de production dans Hugging Face PEFT ---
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

### **Listing B6. Pile hybride 2026–2027 : évolution des prompts (`dspy.GEPA`) et affinage local (`mlx_lm.lora`)**

Le protocole final reflète le standard à deux boucles de 2026–2027 : d'abord une compilation non paramétrique des instructions avec réflexion de Pareto, puis, lorsqu'une adaptation locale confidentielle est requise, l'exécution de DoRA 4 bits sur Apple Silicon (MLX).

```python
# Partie 1. Compilation des prompts via DSPy + GEPA (avant de décider d'affiner les poids)
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """Extrait les entités structurées du document strictement selon le schéma."""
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

# Partie 2. Affinage local confidentiel QDoRA sur Apple Silicon (MLX)
# Exécuté localement sans envoyer de données vers le cloud (base 4 bits -> QDoRA automatique) :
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

## **Annexe C : Matrice de prise en charge des méthodes d'affinage dans `basalt`**

Cette annexe met en correspondance les mécanismes et protocoles d'affinage présentés dans cette monographie (2018–2027) avec l'état de `basalt` (`main`, `v0.18.0` / vagues 12–17) au 11 décembre 2026. Le statut « **pris en charge** » n'est attribué que si le mécanisme est accessible via une commande CLI enregistrée, un drapeau, une route REST, une cible `QuantizationTarget` ou un outil MCP avec de vrais poids ; les ébauches internes non reliées au CLI/aux entraîneurs, la couverture partielle ou les drapeaux expérimentaux différés sont indiqués comme « **partiel** ».

La liste de contrôle de ces lignes pour le recueil d'exercices de la deuxième monographie est suivie dans l'issue [#1075](https://github.com/goodmai/basalt/issues/1075) (en complément du recueil de la première monographie [#816](https://github.com/goodmai/basalt/issues/816)).

### 1. Transfert classique, méthodes sélectives et reparamétrisation PEFT (2018–2026)

| Méthode / mécanisme | Chapitre (année) | Statut dans `basalt` | Où dans `basalt` (symboles, fichiers, issue) |
|---|---|---|---|
| ULMFiT (taux d'apprentissage discriminatif, STLR, dégel progressif) | 2018 | pas encore | Les entraîneurs de `basalt` entraînent des adaptateurs PEFT ou des lignes éparses de vocabulaire plutôt qu'un modèle complet avec un calendrier par couche. |
| Adaptateurs additifs (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | pas encore | Les adaptateurs séquentiels et parallèles en goulot d'étranglement ne sont pas implémentés (des adaptateurs à latence d'inférence nulle sont utilisés à la place). |
| Adaptation sélective et éparse (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | partiel | L'affinage épars de lignes individuelles d'embedding et de `lm_head` est implémenté ([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)) ; les masques Diff Pruning / FishMask et les ondelettes WaveFT sont absents. |
| Prefix-Tuning, Prompt Tuning, P-Tuning et (IA)³ | 2021–2022 | pas encore | Les préfixes continus entraînables et les vecteurs d'échelle d'activation $l_k, l_v, l_{\text{ff}}$ ne sont pas implémentés. |
| LoRA et rsLoRA (+ recette *« LoRA Without Regret »*) | 2021, 2023, 2025 ; B1, B2 | pris en charge | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` et `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), MCP `train_experts` / `adapter_apply`, import PEFT avec `use_rslora` ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)) et fusion lors de la conversion ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (décomposition en norme et direction) | 2024 ; B1, B2, B6 | pris en charge | Parité complète entraînement, service et conversion/fusion (`--adapter-method dora`, `DoRALinear` / `QDoRALinear` FP32 avec plancher `1e-8`, norme algébrique sans déquantification, préservation de `globalScale` NVFP4 et `restorable(_:)` dans [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (triplets SVD et budget de rang dynamique) | 2023 ; B1, B2 | pris en charge | Calendrier complet AdaLoRA (importance et incertitude lissées $\bar{I}^{(t)} \cdot U^{(t)}$ selon Zhang et al., mise à l'échelle par rang actif $s \cdot r_{\text{init}} / r_{\text{active}}$, `orthRegWeight`, `tinit`/`tfinal`/`deltaT`) raccordé à tous les entraîneurs ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)), plus import PEFT `ADALORA` (`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) dans [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) et [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) et OFT (adaptation orthogonale) | 2021–2024 | pris en charge | Pleinement pris en charge via `--adapter-method phm \| oft` ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| Initialisation spectrale et QR (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025 ; B1 | pris en charge | SVD randomisée (`pissa`, `--svd-niter`), QR orthogonal (`olora`), SVD d'activations + redistribution des rangs (`eva`, `--eva-samples`, `--eva-redistribute-ranks`), CorDA orienté contexte (`corda-ipm`, `corda-kpm` avec Woodbury bas rang pour $d_{\text{in}} > 4096$ et `--corda-protected-prompts`) et DST-II (`loram`, `--loram-energy-select`) pour LoRA et DoRA via `--adapter-init` et `--spectral-export compensated \| svd-compressed \| residual-base` ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)) ; `--assume-residual-base` et `quant_aligned_init` pris en charge en service et `basalt models convert`. |
| Bases alternatives de bas rang et non linéaires (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | pas encore | Les bases aléatoires figées (VeRA), la 2D-DFT (FourierFT), les produits d'Hadamard (HiRA) et LR-LoRA non linéaire ne sont pas implémentés. |
| LoRA+ (pas asymétrique $\eta_B = \lambda \eta_A$) | 2024 ; B2 | pris en charge | Pleinement câblé sur CLI/MCP/Compose v2 (`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)), avec reprise complète de checkpoint sur AdamW, Muon, MuonClip et SOAP dans [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) et gardes [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore et Q-GaLore (projection de gradient de bas rang) | 2024 ; B3 | pas encore | La projection SVD des gradients $P_t^\top G_t$ et les moments Adam compressés à la manière du Listing B3 ne sont pas implémentés. |
| Optimiseurs matriciels d'adaptateurs : Muon, MuonClip et SOAP | 2024–2025 | pris en charge | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. Affinage sensible à la quantification, FP4 natif et audit de qualité (2023–2026)

| Méthode / mécanisme | Chapitre (année) | Statut dans `basalt` | Où dans `basalt` (symboles, fichiers, issue) |
|---|---|---|---|
| QLoRA / NF4 (adaptateurs sur base quantifiée et NormalFloat 4 bits) | 2023 ; B2 | pris en charge | Les adaptateurs s'entraînent et s'exécutent sur bases 4 bits, `mxfp4` et `nvfp4` ([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), noyaux natifs `nf4:32\|64\|128` ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits` (`QuantizedLRPolicy`) ; la fusion d'adaptateurs passe par décodage dense ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | pris en charge | Initialisation résiduelle en flux via `--quant-recipe loftq \| qpissa \| ir-qlora` et `--adapter-init loftq \| qpissa \| ir-qlora` ([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), fusion QA-LoRA par groupe sans déquantification (`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IRC dans IR-QLoRA ([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)) et chargement d'adaptateurs résiduels via `--initial-adapter` et `quant_aligned_init` dans [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (optimisation post-quantification des codes et échelles) | 2024 | pris en charge | `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` dans [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift) et [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (transformée d'Hadamard par bloc + Flip-Refinement) | 2025–2026 | pris en charge | Cibles `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq` et `--experimental-macaq-refine` ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (fausse quantification STE et entraînement aligné déploiement) | 2024–2026 | partiel | L'émulateur STE [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) et le service de checkpoints QAT pré-entraînés (ex. Gemma 4 QAT) fonctionnent, mais `--qat-refine` en conversion est actuellement rejeté (`unwiredOptions` dans [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [#616](https://github.com/goodmai/basalt/issues/616)). |
| 4 bits natif : NVFP4 et MXFP4 | 2025–2026 | pris en charge | Intégration complète de `nvfp4` et `mxfp4` dans [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), import sans perte NVIDIA ModelOpt NVFP4 ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)) et LoRA sur `nvfp4`/`mxfp4` ([#675](https://github.com/goodmai/basalt/issues/675)). L'entraînement matériel W4A4 sur Blackwell/MI355X sort du périmètre d'Apple Silicon. |
| e-means (k-means mini-lot EMA pour dictionnaires et embeddings) | 2026 | partiel | L'algorithme central est implémenté dans `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) et [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045)) ; l'intégration à MACaQ ([#929](https://github.com/goodmai/basalt/issues/929)), la liaison LeJEPA ([#930](https://github.com/goodmai/basalt/issues/930)) et la tête de cluster ([#937](https://github.com/goodmai/basalt/issues/937)) sont en cours. |
| Suite de qualité (divergence KL, top-1 et PPL vs référence BF16) | 2026 | pris en charge | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. Alignement par préférences, distillation et post-entraînement RL (2022–2026)

| Méthode / mécanisme | Chapitre (année) | Statut dans `basalt` | Où dans `basalt` (symboles, fichiers, issue) |
|---|---|---|---|
| RLHF avec PPO (modèle de récompense + critique PPO-ptx) | 2022 | pris en charge | Entraîneur compact à tronc partagé (`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)) : extracteur caché final figé, `reward_head` Bradley–Terry, substitut écrêté + critique `value_head` avec GAE, borne KL Schulman `[-20, 20]` et ancre NLL `ppo-ptx` (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO et ADPO | 2023 | pris en charge | DPO hors ligne via `basalt models train --dpo-pairs` ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)) avec gardes contre l'effondrement d'entropie (`--max-sharpening-tax`, `--min-entropy`), plus ADPO segmenté + EMA via MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO et RLVR | 2024–2025 ; B4 | pris en charge | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134)) implémente Clip-Higher, `DynamicPromptPool`, `loss_type="dapo"` au niveau jeton, pénalité de surlongueur et vérificateurs déterministes (`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, `code` hors ligne `@sha256:`). |
| ORPO, SimPO, KTO, RLOO et GDPO | 2024–2026 | pris en charge | Pertes sans référence (`ORPO`, `SimPO`) et `KTO` non apparié dans [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, SFT→SimPO en deux étapes `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)) ; avantages normalisés `RLOO` et multicanaux `GDPO` dans [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| Distillation de connaissances et de raisonnement (Sequence KD et On-Policy Reverse KL) | 2025 | pris en charge | `basalt models distill` avec `--include-reasoning`, `--filter verify` et `--on-policy` via `/v1/score` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |

### 4. Composition, chirurgie des poids, co-conception KV et évolution des prompts (2023–2027)

| Méthode / mécanisme | Chapitre (année) | Statut dans `basalt` | Où dans `basalt` (symboles, fichiers, issue) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT) et MoE-LoRA | 2023–2025 ; B5 | pris en charge | `basalt models compose` (`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `moe` avec `--moe-shared-a`/`--moe-dataset`), entraînement/service `--adapter-method moe-lora` et conversion `--moe-fuse-mean`, REST `POST /v1/models/compose`, MCP `adapter_compose` et `train_experts` ; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (auto-édition des poids sans gradient) | 2026 | pris en charge | Moteur expérimental v1/v2 (`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit` ; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)) ; Protocol 2, opérandes Session-8, compression de contexte et pont WSC/DKE suivis dans [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074). |
| Audit / Heal Vocab (réparation des lignes de jetons non entraînées) | 2026 | pris en charge | `basalt models audit-vocab` ([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab` ([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)) et [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (compilateur d'espace des poids `.bwst` et édition `.bwse`) | 2026 | pas encore | Épopée architecturale [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) et intégration [#1074](https://github.com/goodmai/basalt/issues/1074) ; aucun code dans `Sources/` pour l'instant. |
| Co-conception du cache KV : LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | pas encore | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift) et les espaces de noms d'adaptateurs isolés ([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)) sont pris en charge, sans correctif analytique PatchKV ni KV partagé entre plusieurs LoRA. |
| Évolution des prompts et cascade BetterTogether (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027 ; B6 | partiel | L'optimiseur de Pareto natif `dspy.GEPA` n'est pas intégré ; sont implémentés l'optimiseur local [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90)) et les points d'accroche moteur de la boucle externe `sb-ai-lab/evolution` ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)). |
| Affinage local et fédéré (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027 ; B6 | partiel | L'entraînement local d'adaptateurs sur bases quantifiées sur Apple Silicon MLX est pleinement pris en charge dans `basalt` et `mlx_lm.lora` ; les modules [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) et [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) ne sont pas raccordés au CLI/serveur, et Per-FedLoRA et FedMed-LoRA ne sont pas implémentés. |

### 5. Pareto de quantification, MACaQ, upcycling, provenance d'artefacts et parité sur poids réels des vagues 12–17 et `v0.18.0` (2026–2027)

| Méthode / mécanisme | Chapitre (année) | Statut dans `basalt` | Où dans `basalt` (symboles, fichiers, issue) |
|---|---|---|---|
| Pareto de quantification Apple Silicon et calibration des valeurs aberrantes (Quantization Pareto, vagues 12–17) | 2026 ; #1214 | pris en charge | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, Zero-Swap Watchdog sur `vm_stat`), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md) et [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Conteneur `.bslt` RFC-001 et provenance par lockfile (`BSL-301`..`BSL-303`) | 2026 ; RFC-001 | pris en charge | Empaquetage d'artefacts `.bslt` aligné sur 16 Kio et `mmap` zéro-copie (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) plus `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Parité modèles et quantification des vagues 12–17 (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | pris en charge | `Qwen4` MACaQ + primitives Metal fusionnées ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`) et `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| Runtime adaptatif et planification dynamique de topologie (`BSL-101..402`) | 2026–2027 | pris en charge | `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, IR exotique `BSL-401`), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`) et `BSL-202` (`AdaptiveKVScheduler`) appliquant les budgets UMA quantifiés/adaptés ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Noyau Metal fusionné de flip `MACaQ` et quantification sur poids réels 3D MoE / W4A4–W4A8 (`v0.18.0`) | 2026 | pris en charge | Noyau Metal fusionné de flip, acceptation invariante d'échelle, départage E2M1, dé-transformation GGUF MoE 3D, drapeau `screenMXFP4`, alignement DiT BF16 `preScale` et repli W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| Upcycling `PHOTON` Qwen3 QK-Norm et maîtrise vérifiable `TS Solver v3 95%` (`v0.18.0`) | 2026 | pris en charge | Upcycling QK-Norm optionnel depuis Qwen3 vers `PHOTON` avec `L=1` `recGen`, aller-retour cache épars, ordre des couches U-Net et initialisation des ponts ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)), plus **TS Solver v3 95%** (maîtrise 95,00 % sur 7 compartiments `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| Clôtures multimodales sur poids réels `v0.18.0` et `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | pris en charge | Clôtures sur poids réels pour `Ideogram-4.6-dev`, `LTX-2.5` (DiT 48L + 3D VAE), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` et `Theta-3B`, plus réutilisation PromptCache et `ForwardProbe` `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) sur `Qwen4-35B-A3B` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**Total (mis à jour vagues 12–17 et `v0.18.0`, 2026-12-11) : 40 lignes — 28 prises en charge, 5 partielles, 7 pas encore.**

## **Bibliographie**

L'index bibliographique réunit **141 sources primaires** (articles scientifiques, revues systématiques, rapports techniques et dépôts ouverts de la période 2018–2027) sur lesquelles s'appuie le texte de la monographie :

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
