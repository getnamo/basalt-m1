# **Evolución cronológica de los métodos de ajuste fino (fine-tuning) de grandes redes neuronales (2018–2027): taxonomía, mecanismos matemáticos, puntos de referencia y protocolos**

**Autor:** Aleksei Boklag · **Licencia:** texto [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es), listados de código MIT · Publicado en [basalt](https://github.com/goodmai/basalt), 3 de diciembre de 2026 · Parte II (continuación de la [Monografía 1](evo.es.md)) · Libro de ejercicios: issue [#1075](https://github.com/goodmai/basalt/issues/1075) · Traducido del original ruso con ayuda de IA; la [versión rusa](finetune.ru.md) es la de referencia. · Idiomas: [Русский](finetune.ru.md) · [English](finetune.en.md) · [Français](finetune.fr.md) · **Español** · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **Introducción**

La evolución del ajuste fino (*fine-tuning*) de grandes redes neuronales entre 2018 y 2027 representa una transición continua desde la actualización intensiva en recursos de todos los parámetros del modelo hacia la adaptación de precisión de subespacios de baja dimensión, matrices nativas de 4 bits en hardware y políticas estocásticas de razonamiento. El motor principal de este proceso fue el crecimiento exponencial de la escala de las arquitecturas base —desde 120 millones de parámetros en GPT-1 y 1,5 mil millones en GPT-2 hasta 175 mil millones en GPT-3 y un estimado de 1,76 billones en modelos de clase GPT-4 (según la revisión de Wang et al., 2025)—, que superó al crecimiento de la capacidad y el ancho de banda de la memoria de vídeo de los aceleradores. Los métodos de ajuste fino eficiente en parámetros (PEFT — *Parameter-Efficient Fine-Tuning*) permitieron adaptar modelos de lenguaje, difusión y multimodales a tareas especializadas entrenando menos del 0,01–1 % del total de parámetros, reduciendo los requisitos de VRAM entre 3 y 16 veces y logrando con frecuencia paridad o superioridad frente al ajuste fino completo (*Full Fine-Tuning*, FFT).  
La enumeración bibliográfica directa de más de mil publicaciones individuales dentro de un único informe analítico resulta impracticable; por ello, la base empírica de este estudio se construye sobre la síntesis de cortes cienciométricos, metarrevisiones revisadas por pares y fuentes primarias que abarcan miles de trabajos entre 2018 y 2026 (a finales de 2026, con extrapolación de tendencias industriales confirmadas hacia 2027). El volumen anual total de publicaciones científicas sobre modelado del lenguaje creció de 3 050 artículos en 2020 a 96 922 artículos en 2025; una revisión sistemática específica sobre adaptación y precisión factual de LLM (2021–2025) indexó 818 artículos primarios de IEEE Xplore, arXiv, ACM DL, ScienceDirect y SpringerLink; y un análisis bibliométrico sobre modelos lingüísticos pequeños energéticamente eficientes (2021–2026) registró un salto de 3 artículos en 2021 a 256 en 2024 y 735 en 2025. El artículo fundacional de LoRA (Hu et al., 2021) superó las 26 600 citas en Semantic Scholar hacia 2026, y el trabajo sobre QLoRA (Dettmers et al., 2023) casi las 6 500 citas (habiendo entrenado los propios autores más de 1 000 modelos dentro de un único ciclo empírico). Las principales revisiones taxonómicas en *Nature Machine Intelligence* (Ding et al., 2023; 1 387 citas), *arXiv:2403.14608* (Han et al., 2024; 837 citas), *Artificial Intelligence Review* (Wang et al., 2025; más de 100 métodos), *IEEE TPAMI* (Xu et al., 2026), *TACL* (2026) y *Findings of EMNLP* (Ploner & Akbik, 2026) confirman que las variantes de la familia LoRA conforman alrededor del 70 % de todas las innovaciones metodológicas del PEFT moderno.  
Toda la historia del ajuste fino se divide en tres oleadas tecnológicas. La primera oleada (2018–2022) resolvió el problema de la explosión paramétrica, avanzando desde la descongelación por capas y los módulos adaptadores integrados hasta la reparametrización lineal sin latencia de inferencia (LoRA) y el alineamiento con preferencias humanas mediante RLHF/PPO. La segunda oleada (2023–2024) superó la barrera de VRAM y la brecha de optimización respecto al ajuste fino completo gracias a la cuantización de 4 bits (QLoRA), la asignación adaptativa de rangos (AdaLoRA), la descomposición de pesos en magnitud y dirección (DoRA), la inicialización espectral (PiSSA, OLoRA), la proyección de gradientes (GaLore) y la eliminación del modelo de recompensa o crítico (DPO, ORPO, SimPO, GRPO). La tercera oleada (2025–2027) desplazó el centro de gravedad desde el simple aprendizaje supervisado (SFT) hacia el aprendizaje por refuerzo con recompensas verificables para el razonamiento (RLVR: DeepSeek-R1, DAPO), el entrenamiento nativo en 4 bits en hardware (NVFP4, MXFP4), la composición dinámica de microadaptadores (MoE-LoRA, LoRA Soups), el codiseño con la compresión de la caché KV y un filtrado económico estricto en el que la modificación de pesos se combina con la evolución automatizada de prompts (DSPy + GEPA).

## **Clasificación de los enfoques de ajuste fino**

En las metarrevisiones de 2023–2026, la división tripartita clásica del PEFT (métodos aditivos, selectivos y de reparametrización) se amplió a siete clases funcionales que abarcan también la optimización de memoria de gradientes, el entrenamiento consciente de la cuantización, el alineamiento de políticas y la composición de adaptadores.

| Clase de enfoques | Mecanismo clave | Tecnologías representativas | Proporción de parámetros entrenables | Latencia en inferencia | Compromiso principal |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Ajuste fino completo y proyección de gradientes** | Actualización de todos los pesos $W \in \mathbb{R}^{d \times k}$ directamente o mediante proyección de bajo rango de gradientes y estados del optimizador | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100 % (actualización de rango completo) | Nula | Máxima expresividad sin techo de bajo rango, pero mayor riesgo de olvido catastrófico |
| **2. Métodos aditivos (módulos y prompts blandos)** | Inserción de nuevas capas secuenciales/paralelas («cuellos de botella») o prefijos continuos entrenables con la base congelada | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0,02–6,0 % | Ralentización del 20–60 % (salvo (IA)³) | Alta modularidad, pero mayor latencia en inferencia y consumo de ventana de contexto en los prefijos |
| **3. Métodos selectivos y dispersos (Selective / Sparse)** | Descongelación de un subconjunto estrecho de pesos existentes o entrenamiento de máscaras dispersas en el dominio espacial o wavelet | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0,01–0,5 % | Nula (tras la suma) | Capacidad de generar actualizaciones de rango completo (WaveFT), pero vectorización hardware más compleja de gradientes dispersos |
| **4. Reparametrización (familia LoRA)** | Aproximación del incremento de pesos $\Delta W$ mediante producto de matrices de bajo rango, descomposición de normas o bases espectrales | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0,01–1,5 % | Nula (tras fusionar $W_0 + \Delta W$) | Equilibrio óptimo entre calidad y velocidad; alta sensibilidad a la tasa de aprendizaje y elección de módulos (all-linear) |
| **5. Ajuste fino consciente de la cuantización (Q-PEFT / FP4 QAT)** | Almacenamiento de la base en 2–4 bits con descuantización al vuelo (NF4) o multiplicaciones matriciales nativas de 4 bits (NVFP4/MXFP4) | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0,1–1,5 % (o 100 % en QAT) | Nula (con FP4 nativo o QA-LoRA) | Ahorro de VRAM de hasta 75–79 %, aunque en QLoRA clásico la fusión directa de un adaptador de 16 bits en una base de 4 bits pierde precisión |
| **6. Alineamiento de preferencias y postentrenamiento con RL** | Optimización de la política sobre preferencias por pares, evaluaciones binarias o verificadores deterministas (RLVR) | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | Modelo completo o LoRA (hasta $r = 1$) | Nula | RL generaliza mejor a razonamientos complejos que SFT (propenso a memorizar), pero exige control de entropía |
| **7. Composición, fusión y evolución de prompts** | Combinación de adaptadores independientes en pesos (merging), enrutamiento por token (MoE-LoRA) o compilación evolutiva de instrucciones | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0 % (merging / GEPA) o pequeño enrutador | De nula a mínima | Mitiga conflictos entre tareas («efecto balancín») y a menudo sustituye al entrenamiento de pesos con pocos datos |

La relevancia práctica de esta clasificación viene determinada por tres cuellos de botella sistémicos del entrenamiento neuronal: el volumen de los estados del optimizador, la memoria de los pesos base y activaciones durante la retropropagación, y la latencia al servir peticiones. En los primeros trabajos de 2019–2021, la reducción del número de parámetros entrenables solía equipararse a un ahorro proporcional de memoria GPU. Sin embargo, la auditoría empírica a gran escala de Lialin et al. (2023) y el análisis de activaciones de Zhang et al. (2023) demostraron que esta dependencia es no lineal: incluso congelando el 99,5 % de los pesos de la red base, la retropropagación a través de los adaptadores obliga a almacenar las activaciones intermedias, y la propia base congelada de 65 mil millones de parámetros en formato de 16 bits ocupa por sí sola unos 130 GB. Fue precisamente la eliminación secuencial de estas limitaciones —primero los estados del optimizador, luego el almacenamiento de la base, después las activaciones y, finalmente, la calidad del razonamiento— lo que marcó toda la lógica cronológica del campo.

## **2018–2019: Transferencia universal del conocimiento y primeros adaptadores aditivos**

### **2018: ULMFiT y el nacimiento del ajuste fino estable de modelos lingüísticos**

Antes de 2018, la transferencia del aprendizaje en procesamiento del lenguaje natural (PLN) se limitaba principalmente a transferir *embeddings* estáticos de palabras en la primera capa de la red. El trabajo de Jeremy Howard y Sebastian Ruder **ULMFiT** (*Universal Language Model Fine-Tuning*, ACL 2018) demostró que un modelo lingüístico preentrenado puede ajustarse por completo y de forma estable en la tarea objetivo sin olvido catastrófico. Los autores formularon un protocolo en tres etapas (preentrenamiento en corpus general → ajuste del modelo de lenguaje en textos del dominio → ajuste del clasificador) y propusieron tres técnicas algorítmicas que quedaron establecidas en la práctica:

> 1. **Ajuste fino discriminativo (Discriminative Fine-Tuning).** Dado que las capas inferiores extraen rasgos lingüísticos generales y las superiores codifican la semántica del dominio, los parámetros $\theta$ se dividen por capas $\{\theta^1, \dots, \theta^L\}$ con una tasa de aprendizaje decreciente geométricamente:
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> El divisor 2,6, ajustado empíricamente, protege las representaciones fundamentales de las capas inferiores frente a su degradación.  
> 2. **Planificación triangular inclinada del paso de aprendizaje (Slanted Triangular Learning Rates, STLR).** La tasa de aprendizaje $\eta_t$ crece primero linealmente de forma rápida durante una fracción $\text{cut\_frac}$ de las iteraciones (habitualmente 0,1 del total de pasos $T$) y luego decae suavemente con una razón mínimo/máximo $\text{ratio}$ (habitualmente 32):
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{si } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{en otro caso} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> Este esquema sentó el estándar de las planificaciones modernas con calentamiento y decaimiento (*warmup + decay*).  
> 3. **Descongelación gradual (Gradual Unfreezing).** En la fase de clasificación, el entrenamiento comienza únicamente con la última capa y en cada época se descongela una capa inferior adicional.

En seis puntos de referencia de clasificación de textos, ULMFiT redujo la tasa de errores en un 18–24 % (incluido un 23,7 % en AG News) y, con apenas 100 ejemplos etiquetados, igualó la calidad del entrenamiento desde cero sobre una muestra 100 veces mayor.

### **2019: Adaptadores aditivos de Houlsby (Bottleneck Adapters)**

Con la transición de la industria hacia los transformadores (BERT, GPT-2), se comprobó que el ajuste fino completo generaba una copia independiente de varios gigabytes de pesos por cada tarea. En 2019, Neil Houlsby y coautores (ICML 2019) presentaron **Adapter Tuning** (adaptadores de Houlsby, *AdapterH*) —el primer método PEFT sistemático para arquitecturas transformadoras—.  
Todos los pesos originales de la red permanecen congelados y, tras las subcapas de autoatención y FFN, se insertan módulos compactos con arquitectura de «cuello de botella» (*bottleneck*) y conexión residual:  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

donde la matriz $W_{\text{down}} \in \mathbb{R}^{d \times r}$ comprime la representación oculta $h \in \mathbb{R}^d$ a la dimensión $r \ll d$, $f(\cdot)$ es una activación no lineal y $W_{\text{up}} \in \mathbb{R}^{r \times d}$ restaura la dimensionalidad. La inicialización de los pesos del adaptador con valores cercanos a cero garantiza que al inicio el bloque actúe casi como una transformación identidad. Entrenando entre el 0,1 y el 6 % de los parámetros, los adaptadores de Houlsby igualaron al ajuste fino completo. Una variante más económica, **AdapterP** (Pfeiffer et al., 2020/2021), dejó únicamente un adaptador tras FFN y LayerNorm. Sin embargo, análisis comparativos posteriores revelaron dos desventajas importantes de la familia: AdapterP perdía hasta 15 puntos porcentuales frente a AdapterH al crecer la escala del modelo, y la inserción secuencial de capas incrementaba la latencia de inferencia en un 20–60 %.

## **2020: Adaptación dispersa e hipótesis de baja dimensionalidad intrínseca**

En 2020 se perfilaron dos nuevas direcciones: la actualización selectivo-dispersa de los pesos iniciales y la fundamentación teórica de la compresión del espacio de adaptación. En el método **Diff Pruning** (Guo et al., ACL 2020/2021), los pesos actualizados se escriben como $\theta = \theta_0 + \delta$, imponiendo sobre el vector de incrementos $\delta$ una aproximación diferenciable de la norma $L_0$ mediante máscaras estocásticas:

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

Aunque tras el entrenamiento solo cambia alrededor del 0,5 % de los parámetros, durante el entrenamiento se requiere almacenar máscaras densas y gradientes de dimensión completa (hasta un 200 % del número de parámetros base), lo que restringió su adopción práctica. Ese mismo año, Zhao et al. (EMNLP 2020) demostraron la competitividad del aprendizaje de máscaras binarias sobre modelos lingüísticos congelados.  
El avance teórico decisivo del año fue el trabajo de Aghajanyan et al. **«Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning»** (2020 / ACL 2021). Optimizando un vector compacto $\theta^d \in \mathbb{R}^d$ proyectado al espacio completo de pesos $\mathbb{R}^D$ mediante la transformada rápida Fastfood ($\theta^D = \theta_0^D + P(\theta^d)$ —esquema *Intrinsic SAID*—), los autores midieron la dimensionalidad intrínseca $d_{90}$ (número mínimo de grados de libertad para alcanzar el 90 % de la calidad del ajuste fino completo). Para RoBERTa-base (125M parámetros), $d_{90}$ fue de apenas 896 parámetros (frente a 0,3M en la posterior LoRA), y cuanto mayor era la escala de preentrenamiento del modelo, *menor* resultaba su dimensionalidad intrínseca en tareas objetivo. Esta regularidad preparó directamente el avance conceptual de 2021.

## **2021: Revolución LoRA, ajuste fino selectivo y prompts blandos**

### **LoRA (Low-Rank Adaptation, Hu et al.)**

En junio de 2021, investigadores de Microsoft Research publicaron **LoRA** (ICLR 2022), que se convirtió en el estándar base del ajuste fino eficiente en parámetros. Trasladando la hipótesis de baja dimensionalidad intrínseca al *incremento* $\Delta W$ de cada matriz lineal $W_0 \in \mathbb{R}^{d \times k}$ del transformador, LoRA congela $W_0$ y representa la actualización como el producto de dos matrices de bajo rango $B \in \mathbb{R}^{d \times r}$ y $A \in \mathbb{R}^{r \times k}$ con $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

Aquí $\alpha$ es un hiperparámetro de escalado (a menudo fijado en 16/32 o proporcional al rango $\alpha = 2r$) que estabiliza la amplitud de actualización al variar $r$.  
La inicialización está diseñada para que el arranque coincida exactamente con el modelo base: la matriz $A$ se rellena con ruido gaussiano aleatorio (o distribución uniforme de Kaiming en la biblioteca Hugging Face PEFT) y $B$ estrictamente con ceros, lo que produce $\Delta W = BA = 0$ en el paso cero. La ventaja ingenieril clave fue la linealidad de la transformación: una vez terminado el entrenamiento, el adaptador se suma matemáticamente a los pesos base:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

ofreciendo **sobrecarga nula en inferencia** —el modelo opera con exactamente la misma latencia que la red original—. Desde el punto de vista de la dinámica de optimización, los gradientes respecto a las matrices del adaptador adoptan la forma:

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

Para una tasa de aprendizaje $\eta$ pequeña, el cambio efectivo de la matriz por iteración se aproxima por $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$, es decir, LoRA actúa matemáticamente como un compresor implícito de los gradientes completos de la capa base.  
En GPT-3 175B, la aplicación de LoRA ($r = 4$ en las proyecciones $W_q, W_v$) redujo los parámetros entrenables 10 000 veces (a 4,7M, alrededor del 0,003–0,01 % de la base), redujo el consumo de VRAM durante el entrenamiento a un tercio (de 1,2 TB a 350 GB), comprimió el tamaño del checkpoint de 350 GB a 35 MB (permitiendo almacenar 100 adaptadores especializados en 354 GB en lugar de 35 TB) y aceleró el entrenamiento cerca de un 25 % (el rendimiento en V100 pasó de 32,5 a 43,1 tokens/s). Al mismo tiempo, en MNLI-matched LoRA alcanzó el 91,7 % frente al 89,5 % del ajuste fino completo.

### **Líneas paralelas de 2021: BitFit, Prefix/Prompt Tuning, Compacter y FishMask**

Ese mismo año se consolidaron ramas alternativas de PEFT que abordaban la adaptación sin factorización matricial de los pesos. El método **BitFit** (Ben-Zaken et al., 2021 / ACL 2022) mostró que descongelar exclusivamente los vectores de sesgo (*bias*) —cerca del 0,05–0,1 % de los parámetros— logra resultados competitivos en tareas NLU. **Prefix-Tuning** (Li & Liang, 2021) insertó vectores prefijo continuos entrenables $P_K, P_V \in \mathbb{R}^{l_p \times d}$ en las claves y valores de cada capa de atención —$\text{Attn}(Q, [P_K; K], [P_V; V])$— empleando una red MLP auxiliar durante el entrenamiento para estabilizar la convergencia. **Prompt Tuning** (Lester et al., 2021) simplificó la idea a «tokens blandos» solo en la entrada de la red (~0,1 % de parámetros), demostrando la desaparición de la brecha frente al ajuste fino completo por encima de 10 mil millones de parámetros, mientras que **P-Tuning** (Liu et al.) añadió colocación flexible de prompts con codificador LSTM. Por último, **Compacter** (Karimi Mahabadi et al., 2021) comprimió los adaptadores hasta un 0,05–0,07 % de parámetros mediante productos hipercomplejos de Kronecker, y **FishMask** (Sung et al., 2021) aplicó una aproximación diagonal de la matriz de Fisher para entrenar selectivamente el 0,01–0,5 % de los pesos más significativos.

## **2022: Unificación de PEFT, escalado de activaciones y nacimiento de RLHF**

### **Visión unificada de PEFT, (IA)³, DyLoRA y productos tensoriales**

En 2022, el trabajo **Towards a Unified View of Parameter-Efficient Transfer Learning** (He et al., ICLR 2022) redujo los adaptadores, Prefix-Tuning y LoRA a un esquema matemático unificado de modificación de estados ocultos de la forma $h \leftarrow h + s \cdot \Delta h$. Sobre esta base surgieron arquitecturas híbridas como **MAM Adapter** (combinación de adaptadores paralelos escalados en FFN y prefijos en atención; 0,5 % de parámetros) y **UniPELT** (Mao et al., ACL 2022; combinación con compuertas de LoRA, prefijos y adaptadores; 1,0 % de parámetros), aunque pruebas independientes revelaron después su mayor sensibilidad a hiperparámetros bajo recursos limitados.  
Simultáneamente aparecieron tres mecanismos alternativos importantes de parametrización. El método **(IA)³** (*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022) sustituyó los adaptadores matriciales por el escalado elemento a elemento de las activaciones mediante tres vectores entrenables $l_k, l_v, l_{\text{ff}}$:

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

Empleando apenas el 0,02 % de los parámetros, (IA)³ demostró que el PEFT *few-shot* supera al aprendizaje en contexto en precisión y resulta sustancialmente más económico en inferencia. El algoritmo **DyLoRA** (Valipour et al., 2022) introdujo el truncamiento estocástico de rangos (análogo al *Nested Dropout*), entrenando un único par $(A, B)$ simultáneamente para todo el intervalo de rangos $b \in [1, r_{\max}]$ sin reejecuciones. La expresividad algebraica se amplió con **LoHa** (producto de Hadamard de factores de bajo rango) y **KronA** (producto de Kronecker, 0,07 % de parámetros).

### **InstructGPT y la consolidación de RLHF/PPO**

En 2022 cambió radicalmente el propio objetivo del ajuste fino. El estudio de OpenAI **InstructGPT** (Ouyang et al., 2022) demostró que el aprendizaje supervisado (SFT) por sí solo no basta para seguir intenciones complejas del usuario y estableció el flujo **RLHF** (*Reinforcement Learning from Human Feedback*) en tres etapas:

> 1. **Ajuste fino supervisado (SFT)** sobre demostraciones expertas para obtener la política base $\pi_{\text{SFT}}$.  
> 2. **Entrenamiento del modelo de recompensa (Reward Model)** $r_\phi(x, y)$ sobre pares de respuestas $(y_w \succ y_l \mid x)$ ordenadas por humanos bajo el modelo de Bradley–Terry:
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **Optimización de política mediante PPO (PPO-ptx):** maximización de la recompensa predicha con penalización KL frente a la desviación de $\pi_{\text{ref}} = \pi_{\text{SFT}}$ (protección contra *reward hacking*) y mezcla de gradientes de preentrenamiento:
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

El efecto fue espectacular: los evaluadores prefirieron las respuestas de un modelo InstructGPT alineado de 1,3 mil millones de parámetros frente a las de GPT-3 base de 175 mil millones. Sin embargo, la necesidad de mantener simultáneamente en memoria cuatro modelos pesados (política, modelo de referencia, modelo de recompensa y crítico) y la inestabilidad de PPO impulsaron una ola de simplificaciones entre 2023 y 2025.

## **2023: Cuantización (QLoRA), rangos adaptativos (AdaLoRA), contexto largo, DPO y fusión de adaptadores**

Tras la publicación de los pesos abiertos de LLaMA, 2023 trajo avances simultáneos en cinco frentes: asignación adaptativa de rangos, entrenamiento de 4 bits en una sola GPU, ampliación de contexto, alineamiento sin crítico y fusión de adaptadores.

### **AdaLoRA: asignación adaptativa del presupuesto de rangos (Zhang et al., ICLR 2023)**

La LoRA convencional asigna el mismo rango fijo $r$ a todas las capas y matrices $(W_q, W_k, W_v, W_o, \text{MLP})$, aunque la contribución de cada módulo a la adaptación varía drásticamente. **AdaLoRA** (Zhang et al., 2023) parametriza la actualización de forma análoga a la descomposición en valores singulares (SVD), sin el coste de una SVD exacta en cada paso:

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

donde $P \in \mathbb{R}^{d_1 \times r}$ y $Q \in \mathbb{R}^{r \times d_2}$ representan los vectores singulares izquierdos y derechos, y $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ la matriz diagonal de valores singulares. La ortogonalidad se mantiene mediante una penalización en la función de pérdida:

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

La importancia de cada triplete $(P_{*, i}, \lambda_i, Q_{i, *})$ se evalúa mediante el producto peso por gradiente $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$. Para suprimir el ruido estocástico, se introducen la sensibilidad suavizada exponencialmente $\bar{I}^{(t)}$ y la estimación de incertidumbre $U^{(t)}$:

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

La puntuación resultante $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ se agrega por triplete. Partiendo de un rango elevado $r_{\text{init}}$, un planificador global anula progresivamente los $\lambda_i$ menos significativos en las capas «redundantes», redistribuyendo el presupuesto hacia bloques FFN críticos y capas superiores de atención. En DeBERTaV3-base (GLUE), AdaLoRA (1,27M parámetros) alcanzó un 89,46 % de media frente al 88,50 % de LoRA (1,33M) y el 88,25 % del ajuste fino completo, y con menos del 0,1 % de parámetros aportó +1,2 % de F1 en SQuAD 2.0.

### **QLoRA: democratización en 4 bits del ajuste fino (Dettmers et al., NeurIPS 2023)**

Aunque LoRA redujo drásticamente la memoria de los estados del optimizador, cargar el propio modelo base en BF16 seguía siendo la barrera principal. **QLoRA** (Dettmers et al., mayo de 2023) redujo los requisitos de VRAM para ajustar un modelo de 65 mil millones de parámetros de más de 780 GB a menos de 48 GB, permitiendo entrenar en una sola GPU sin degradar la calidad del entrenamiento en 16 bits. La arquitectura de QLoRA se apoya en tres innovaciones:

> 1. **4-bit NormalFloat (NF4).** Tipo de dato de 4 bits óptimo según la teoría de la información para pesos con distribución normal $\mathcal{N}(0, \sigma^2)$. A diferencia de INT4 uniforme, los 16 niveles cuánticos de NF4 se construyen a partir de los cuantiles de la distribución normal estándar (7 niveles negativos, un 0 exacto y 8 niveles positivos normalizados al intervalo $[-1, 1]$), concentrando resolución cerca de cero:
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> Niveles NF4 calculados: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **Cuantización doble (Double Quantization, DQ).** Con cuantización por bloques de tamaño 64, las constantes de escala $c_2^{\text{FP32}}$ consumen $32 / 64 = 0,500$ bits por parámetro. Recuantizar esas constantes en formato FP8 de 8 bits en bloques de 256 con constantes de segundo nivel $c_1^{\text{FP32}}$ recorta el coste adicional a $8/64 + 32/(64 \cdot 256) \approx 0,127$ bits por parámetro. El ahorro neto es de 0,373 bits por parámetro —unos 3,03 GB para un modelo 65B—.  
> 3. **Optimizadores paginados (Paged Optimizers).** Uso de CUDA Unified Memory para volcar automáticamente por páginas los estados de AdamW a la RAM del sistema durante picos de activación (gradient checkpointing en secuencias largas) y devolverlos a VRAM en el paso de actualización.

En las pasadas hacia adelante y atrás, los pesos se descuantizan al vuelo de NF4 al formato de cómputo BF16, pero los gradientes de pesos se calculan únicamente para los adaptadores de 16 bits $L_1, L_2$:

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

En promedio de MMLU 5-shot sobre LLaMA 7B–65B (Alpaca y FLAN v2), QLoRA con NF4+DQ obtuvo un 53,1 % frente al 53,0 % de BF16 y el 52,2 % de FP4, y el modelo ajustado **Guanaco 65B** alcanzó el 99,3 % de la calidad de ChatGPT en Vicuna en 24 horas en una sola GPU.  
Una limitación crítica de QLoRA clásico seguía siendo la pérdida de precisión al fusionar directamente un adaptador de 16 bits con una base de 4 bits (requiriendo recargar la base BF16 para fusionar), así como la divergencia en modo de 2 bits debido al error inicial de cuantización $W - q_N(W)$. A finales de 2023 surgieron dos soluciones específicas. **LoftQ** (Li et al., octubre de 2023 / ICLR 2024) alterna iterativamente cuantización del residuo e inicialización SVD del adaptador antes de iniciar el entrenamiento:

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

En modo de 2 bits NF2 sobre DeBERTaV3-base, LoftQ aportó más de +8 puntos porcentuales en MNLI (87,3–88,0 % frente a 76,5–79,9 % de QLoRA) y convergió de manera estable en CoLA (59,1–60,5), donde QLoRA divergía. Por su parte, **QA-LoRA** (Xu et al., 2023 / ICLR 2024) alineó la dimensionalidad de los adaptadores con los grupos de cuantización, logrando la fusión de pesos directamente en el espacio cuantizado sin volver a FP16.

### **Otras innovaciones clave de 2023: activaciones, compresión, contexto largo, DPO y fusión**

En paralelo con QLoRA y AdaLoRA, los investigadores cerraron otros cinco cuellos de botella sistémicos. **LoRA-FA (Frozen-A)** (Zhang et al., agosto de 2023) resolvió el problema de memoria en *activaciones*: congelar la matriz $A$ inicializada aleatoriamente y entrenar solo $B$ permite guardar durante la retropropagación únicamente la proyección comprimida $XA \in \mathbb{R}^{b \times s \times r}$ de $8 b s r L$ bytes en formato de 16 bits ($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), reduciendo el pico de VRAM en LLaMA2-7B de 55,6 GB a 42,3 GB (hasta 1,4× de ahorro). **VeRA** (Kopiczko et al., octubre de 2023 / ICLR 2024) congeló matrices aleatorias compartidas entre todas las capas $A$ y $B$ (reconstruibles a partir de una única semilla) y dejó entrenables solo dos vectores diagonales de escala $d$ y $b$:

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

reduciendo el número de parámetros de $2 L_{\text{tuned}} d_{\text{model}} r$ a $L_{\text{tuned}}(d_{\text{model}} + r)$ y comprimiendo el archivo del adaptador entre 10 y 100 veces (a cientos de kilobytes). **rsLoRA** (Kalajdzievski, noviembre de 2023) eliminó el desvanecimiento de gradientes en rangos altos ($r \ge 64$) reemplazando el factor $\alpha / r$ por el multiplicador estabilizado por rango $\alpha / \sqrt{r}$:

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

permitiendo escalar eficazmente la capacidad de los adaptadores hacia arriba.  
El problema de ampliar la ventana de contexto fue resuelto por **LongLoRA** (Chen et al., septiembre de 2023 / ICLR 2024). Para sortear la complejidad cuadrática $O(n^2)$ durante el entrenamiento, el método introdujo la **atención dispersa desplazada ($\text{S}^2\text{-Attn}$)**: las cabezas se dividen por la mitad, en la segunda mitad los tokens se desplazan medio grupo y la atención se calcula localmente dentro de los grupos (por analogía con Swin Transformer), asegurando el flujo integral de información. En inferencia el modelo vuelve a la atención completa estándar (compatible con FlashAttention-2). Los autores evidenciaron además la necesidad de descongelar las capas de *embeddings* (<2 % de parámetros) y de normalización (≤0,004 %). A 65 536 tokens, la fracción de FLOPs de atención cayó del 72,2 % al 39,4 %, y en un único nodo 8×A100 el contexto de LLaMA2-7B se amplió a 100 000 tokens (perplejidad en PG-19 de 2,48–2,50 frente a 2,98–3,73 en LoRA estándar).  
En el ámbito del alineamiento supuso un punto de inflexión el método **DPO** (*Direct Preference Optimization*, Rafailov et al., mayo de 2023), que prescindió del modelo de recompensa y del ciclo PPO. De la maximización de recompensa regularizada por KL se deriva una expresión analítica cerrada de la política óptima:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

La sustitución en el modelo de Bradley–Terry cancela la función de partición $Z(x)$ y proporciona una función de pérdida de clasificación directa sobre pares $(y_w, y_l)$:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

Según los datos agregados de réplicas industriales, DPO se aproxima a la calidad de PPO dentro de un margen de 0,3 puntos en MT-Bench con un ahorro de cómputo de unas 10 veces.  
Por último, para combinar modelos y adaptadores entrenados independientemente sin interferencia de ruidos ni conflicto de signos surgieron **TIES-Merging** (Yadav et al., NeurIPS 2023) y **DARE** (Yu et al., 2023). Trabajando con vectores de tarea $\tau_t = \theta_t - \theta_{\text{init}}$, TIES-Merging ejecuta tres etapas: (1) **Trim** —anulación de los parámetros de menor magnitud conservando una fracción $k\%$ (obteniendo $\hat{\tau}_t$)—; (2) **Elect Sign** —elección del signo dominante por amplitud acumulada $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$—; (3) **Disjoint Merge** —promediado únicamente de los valores no nulos $\hat{\tau}_t^p$ coincidentes con el signo elegido, con peso final $\theta_m = \theta_{\text{init}} + \lambda \tau_m$—. **DARE** (*Drop And REscale*) anula aleatoriamente de antemano una proporción $p$ de elementos de los pesos delta y reescala los restantes por $\frac{1}{1-p}$, conservando la esperanza matemática y reduciendo colisiones mutuas (el híbrido **DARE-TIES** se convirtió en estándar en MergeKit y PEFT).

## **2024: Descomposición de pesos (DoRA), inicialización espectral (PiSSA/OLoRA), proyección de gradientes (GaLore) y RL sin crítico**

En 2024, los objetivos centrales pasaron a ser el cierre de la brecha en dinámica de aprendizaje entre PEFT y el ajuste fino completo, la aceleración de la convergencia mediante inicialización matemáticamente fundamentada, la optimización de rango completo en GPU de consumo y la eliminación de costosos modelos críticos.

### **DoRA: descomposición de pesos en magnitud y dirección (Liu et al., ICML 2024 Oral)**

En **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, ponencia Oral en ICML 2024 —1,5 % de aceptación—), investigadores de NVIDIA Research desvelaron la causa profunda de la divergencia dinámica entre LoRA y el ajuste fino completo. Al descomponer una matriz de pesos $W \in \mathbb{R}^{d \times k}$ en un vector de magnitudes $m \in \mathbb{R}^{1 \times k}$ y una componente direccional $V \in \mathbb{R}^{d \times k}$, comprobaron que en el ajuste fino completo los incrementos de magnitud y dirección muestran **correlación negativa** (la red puede rotar suavemente la dirección sin alterar bruscamente la norma), mientras que en la LoRA clásica quedan ligados por una **correlación positiva**, limitando la precisión de ajuste.  
DoRA desacopla ambos grados de libertad de forma explícita:

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

donde $\|\cdot\|_c$ es la norma vectorial $L_2$ por columnas, $m$ se inicializa como $\|W_0\|_c$ y se entrena directamente (añadiendo apenas ~0,01 % de parámetros), y LoRA solo responde del desplazamiento direccional. Para no sobrecargar la memoria con el grafo de retropropagación a través de la norma del denominador, $C = \|V'\|_c$ se desacopla del gradiente (*gradient detachment*) sin pérdida apreciable de precisión. Tras el entrenamiento, $W'$ se pliega en una única matriz con latencia cero en inferencia.  
En ocho benchmarks de sentido común (*Commonsense Reasoning*), DoRA superó a LoRA en toda la familia LLaMA: +3,7 p.p. en LLaMA-7B (78,4 % frente a 74,7 %), +1,0 p.p. en LLaMA-13B (81,5 % frente a 80,5 %), +2,1 p.p. en LLaMA2-7B (79,7 % frente a 77,6 %) y +4,4 p.p. en LLaMA3-8B (85,2 % frente a 80,8 %). La mejora es especialmente marcada en rangos ultrabajos: con $r = 4$ DoRA mantiene un 61,89 % de precisión frente al 39,49 % de LoRA, y con $r = 8$ alcanza un 77,96 % frente al 40,74 %. La combinación de DoRA con cuantización de 4 bits de la base (**QDoRA**) permitió superar a QLoRA en hardware limitado.

### **LoRA+: asimetría de tasas de aprendizaje (Hayou et al., ICML 2024)**

El análisis de LoRA bajo la teoría de anchura infinita ($\mu\text{P}$, *Tensor Programs*; Hayou et al., febrero de 2024) mostró que, debido a las dimensiones transpuestas de $A \in \mathbb{R}^{r \times n}$ y $B \in \mathbb{R}^{n \times r}$, una única tasa de aprendizaje $\eta_A = \eta_B$ produce una dinámica subóptima de aprendizaje de características en redes anchas. Para mantener actualizaciones estables de orden $\Theta(1)$ cuando $n \to \infty$, se requiere un escalado asimétrico:

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

En la práctica, elegir un multiplicador fijo $\lambda > 1$ (del orden de 16 en configuraciones típicas de LLM) acelera la convergencia hasta 2 veces y mejora la precisión un 1–2 % sin coste adicional de memoria ni de cómputo.

### **Inicialización espectral y bases alternativas: PiSSA, OLoRA, EVA, IR-QLoRA y FourierFT**

En 2024 varios trabajos demostraron simultáneamente que sustituir la inicialización aleatoria de $(A, B)$ por una descomposición estructural de la matriz base o de las activaciones acelera drásticamente la convergencia. **PiSSA** (*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024) realiza una SVD rápida de $W = U \Sigma V^\top$, enviando las $r$ componentes singulares principales a las matrices entrenables $B$ y $A$, y la «cola» al residuo congelado $W^{\text{res}}$:

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

Este esquema permite adaptar las direcciones principales de los pesos base desde el primer paso. En la variante de 4 bits **QPiSSA**, es precisamente el residuo $W^{\text{res}}$ el que se cuantiza a NF4, reduciendo el error de cuantización un 19–20 % de media (y hasta un 49 % en proyecciones de claves de LLaMA-3-70B) y elevando la precisión de LLaMA-3-70B en GSM8K del 81,73 % (QLoRA) al 86,05 %. El método afín **OLoRA** (Büyükakyüz, junio de 2024) sustituye la SVD por una rápida factorización QR reducida $W = QR$ ($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$), mejorando el condicionamiento de los gradientes con un coste único mínimo de inicialización.  
Dentro de la adaptación consciente de cuantización en 2024, junto a LoftQ y QA-LoRA destacó **IR-QLoRA** (Qin et al., 2024), orientado a minimizar la pérdida de información en cuantización de 4 bits preservando la entropía y las estadísticas de distribución de los pesos junto con los adaptadores de bajo rango. La inicialización dependiente de datos fue desarrollada por **EVA** (Paischer et al., 2024 —SVD de activaciones de entrada con reparto de rangos según varianza explicada—) y **CorDA** (Yang et al., 2024 —modos de adaptación acelerada IPM y preservación de conocimiento KPM—). Más allá del producto matricial surgieron **FourierFT** (Gao et al., ICML 2024 —entrenamiento de coeficientes dispersos de DFT 2D, que superó a LoRA en LLaMA2-7B con 0,064M parámetros en lugar de 33,5M—) y **RED** (*Representation Editing* —escalado y desplazamiento directo de vectores ocultos $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$—).

### **GaLore y Q-GaLore: entrenamiento de rango completo mediante proyección de gradientes (Zhao et al., ICML 2024)**

**GaLore** (*Gradient Low-Rank Projection*, Zhao et al., marzo de 2024) trasladó la aproximación de bajo rango desde los pesos hacia los *gradientes*, mostrando que la matriz de gradientes $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$) se vuelve de bajo rango durante el entrenamiento. Cada $T$ pasos se calcula mediante SVD del gradiente un proyector ortogonal $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$, tras lo cual los momentos de Adam $(M_t, V_t)$ se mantienen en el espacio compacto $\mathbb{R}^{r \times n}$ y el paso resultante se reproyecta al espacio completo de pesos:

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

Como el subespacio $P_t$ conmuta periódicamente, la actualización acumulada de $W$ sigue siendo de rango completo. El coste total de memoria en pesos y estados del optimizador asciende a $(mn + mr + 2nr)$ frente a $(mn + 3mr + 3nr)$ de LoRA. Combinado con Adam de 8 bits y actualización capa por capa, **8-bit GaLore** redujo la VRAM de preentrenamiento de LLaMA-7B en C4 de 58 GB a 22,0 GB (−63,3 % de memoria total y −82,5 % de memoria del optimizador), haciendo caber el entrenamiento de rango completo de un modelo 7B en una única RTX 4090 de consumo (24 GB) con una perplejidad de validación de ~14,6–15 sobre 20 mil millones de tokens. Su evolución cuantizada **Q-GaLore** (proyección INT4 y adaptación de rango por capa) permitió entrenar LLaMA-7B desde cero en una única RTX 4060 Ti (16 GB).

### **RL sin crítico y alineamiento sin modelo de referencia: GRPO, RLOO, ORPO, SimPO y KTO**

En 2024 se produjo un abandono sistémico del costoso esquema PPO-RLHF en dos direcciones simultáneas. En RL en línea, **DeepSeekMath** (Shao et al., febrero de 2024) presentó **GRPO** (*Group Relative Policy Optimization*), eliminando por completo el modelo crítico y ahorrando alrededor del 40 % de memoria GPU. Para cada consulta $q$, se genera desde la política anterior $\pi_{\theta_{\text{old}}}$ un grupo de $G$ respuestas $\{o_1, \dots, o_G\}$ con recompensas $\{r_1, \dots, r_G\}$, y la ventaja de cada token de la respuesta $o_i$ se fija mediante estandarización intragrupo:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

La función objetivo de GRPO combina el sustituto recortado de PPO con un estimador insesgado y garantizado no negativo de la divergencia KL sobre los tokens muestreados:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

donde $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ y $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$. El algoritmo afín **RLOO** (*REINFORCE Leave-One-Out*, Ahmadian et al., 2024) estima la ventaja mediante una línea base móvil de las restantes $G-1$ generaciones del grupo: $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
En alineamiento fuera de línea, tres nuevos métodos suprimieron la necesidad de almacenar un modelo de referencia $\pi_{\text{ref}}$ y mitigaron el sesgo por longitud propio de DPO. **ORPO** (Hong et al., EMNLP 2024) fusionó SFT y alineamiento en una única función de pérdida monolítica mediante la razón de probabilidades (*odds ratio*) $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

El modelo Mistral-ORPO-$\beta$ (7B) alcanzó un 12,20 % en AlpacaEval 2.0 y un 7,32 en MT-Bench en una sola fase. **SimPO** (Meng et al., NeurIPS 2024) definió la recompensa implícita como la log-probabilidad *promediada por longitud* con un margen objetivo $\gamma > 0$:

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
En Gemma-2-9B-it, una única iteración de SimPO elevó el *length-controlled win rate* en AlpacaEval 2.0 del 51,1 % al 74,6 % con respuestas más concisas. En paralelo, **KTO** (Ethayarajh et al., 2024) adaptó la teoría de las perspectivas de Kahneman–Tversky para entrenar con señales binarias no emparejadas («bueno» / «malo»).

### **Composición de habilidades: LoRA Soups (CAT) y MoE-LoRA**

Para superar el «efecto balancín» en entrenamiento multitarea, en 2024 destacó la composición modular de adaptadores. **LoRA Soups** (Prabhakar et al., octubre de 2024) presentó la concatenación aprendida por capas **CAT** ($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$), donde los coeficientes $\alpha_i^{(\ell)}$ se ajustan en una época sobre un corte de calibración (5 % de las muestras de entrenamiento) con los adaptadores congelados, eliminando el ruido cruzado $B_i A_j$. Los propios autores señalaron una limitación del método: los experimentos cubrían la composición binaria de dos habilidades, y en una prueba de robustez con tres formatos de prompt la mezcla clásica de datos (DATA-MIX) aún superaba a los métodos de fusión. En la rama dinámica, **MoELoRA** y **HydraLoRA** (Tian et al., 2024) combinaron una matriz compartida de compresión $A$ con varias matrices especializadas de expansión $B_i$ conmutadas por un enrutador entrenable.

## **2025: La era del razonamiento RLVR (DeepSeek-R1, DAPO), «LoRA Without Regret» y evolución de prompts (GEPA)**

En 2025 se consolidó el giro desde el SFT imitativo (que memoriza principalmente patrones del conjunto de entrenamiento) hacia el aprendizaje por refuerzo con recompensas verificables (**RLVR** — *Reinforcement Learning with Verifiable Rewards*), que garantiza la transferencia de capacidades de razonamiento.

### **DeepSeek-R1 y DAPO: estabilización del ajuste fino por RL a gran escala**

En enero de 2025, el lanzamiento de **DeepSeek-R1** (arXiv:2501.12948) demostró que aplicar GRPO con verificadores deterministas (comprobación de expresiones matemáticas, pruebas unitarias de código, validación de esquemas formales) eleva la precisión en las olimpiadas matemáticas AIME del 15,6 % al 71,0 %, induciendo autoverificación y revisión de conclusiones intermedias.  
Al reproducir abiertamente esta receta en Qwen2.5-32B, un GRPO ingenuo chocaba contra un techo de 30 puntos en AIME 2024 frente a los 47 de DeepSeek-R1-Zero-Qwen-32B. En marzo de 2025, el equipo de ByteDance Seed y la Universidad Tsinghua presentó **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025), localizando cuatro causas del fallo y aportando sus correcciones exactas:

> 1. **Recorte asimétrico (Clip-Higher).** Con un $\varepsilon = 0,2$ simétrico, un token seguro con probabilidad 0,9 puede crecer hasta 1,08 (el límite superior nunca se activa), mientras que un token exploratorio raro con probabilidad 0,01 se recorta ya en 0,012, provocando colapso de entropía. Separar los umbrales a $\varepsilon_{\text{low}} = 0,2$ y $\varepsilon_{\text{high}} = 0,28$ mantiene la entropía de generación cerca de 0,4 y preserva la diversidad de búsqueda.  
> 2. **Muestreo dinámico (Dynamic Sampling).** Si las $G$ respuestas de un grupo resultan todas correctas o todas incorrectas, la varianza de recompensas es nula ($\hat{A}_{i,t} = 0$) y el gradiente desaparece. DAPO remuestrea el lote hasta cumplir la condición de no degeneración en cada grupo:
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Función de pérdida por token (Token-Level Loss).** Promediar la pérdida primero dentro de cada respuesta ($\frac{1}{|o_i|}$) y luego por grupo ($\frac{1}{G}$) en GRPO diluye el peso de los tokens en cadenas de razonamiento largas e incentiva el alargamiento de respuestas erróneas. DAPO promedia la pérdida uniformemente sobre todos los tokens del grupo y desactiva la penalización KL:
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **Penalización suave para respuestas excesivamente largas (Overlong Reward Shaping).** Cortar bruscamente la generación en el límite $L_{\max}$ con recompensa $-1$ introduce ruido en el gradiente. Se introduce una zona amortiguadora lineal $L_{\text{cache}}$ (en los experimentos $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$):
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

La activación secuencial de estos mecanismos elevó la puntuación de Qwen2.5-32B en AIME 2024 de 30 a 50 puntos (superando los 47 puntos de DeepSeek-R1-Zero-Qwen-32B en la mitad de pasos), aunque los analistas señalan que la ablación original se realizó en un único benchmark y modelo base sin estimar dispersión entre semillas. Con todo, hacia 2026 `loss_type="dapo"` se convirtió en el modo predeterminado en `GRPOTrainer` de la biblioteca Hugging Face TRL.

### **«LoRA Without Regret» (Schulman & Thinking Machines Lab, septiembre de 2025)**

En 2024, el trabajo «LoRA Learns Less and Forgets Less» (Biderman et al.) registraba un rezago de LoRA frente al ajuste fino completo en matemáticas y código (donde FFT genera perturbaciones de rango 10–100 veces mayor). Sin embargo, en septiembre de 2025 el estudio de John Schulman y Thinking Machines Lab **«LoRA Without Regret»** revisó ese consenso para la era del postentrenamiento. Se comprobó que bajo el algoritmo GRPO en tareas matemáticas (MATH, GSM8K), incluso una **LoRA de rango $r = 1$** alcanza paridad con el ajuste fino completo. En una réplica independiente (blog de Orchestra Research, finales de 2025 – enero de 2026), LoRA de rango 1 alcanzó un 56 % de precisión en el paso 50 (estabilizándose en torno al 52 %) con un 100 % de cumplimiento de formato, mientras que el ajuste fino completo con paso alto colapsó al 0 % y con paso bajo se degradó desde un pico del 43,8 % hasta el 33,3 %. La receta práctica clave consistió en pasar de adaptar solo capas de atención a adaptar **todas las capas lineales** (`target_modules="all-linear"`, MLP incluido) con una tasa de aprendizaje elevada. Según casos de ingeniería del ecosistema NVIDIA NeMo, en diciembre de 2025 el equipo de Mind Lab escaló con éxito GRPO con LoRA a un modelo de 1 billón de parámetros sobre 64 GPU H800.

### **Adaptadores de alto rango, codiseño de sistemas y evolución de prompts (GEPA)**

En 2025 se perfilaron tres vectores tecnológicos adicionales. En primer lugar, métodos para superar el techo de bajo rango sin inflar parámetros: **HiRA** (Huang et al., ICLR 2025) utilizó el producto de Hadamard elemento a elemento para generar actualizaciones de alto rango, logrando un 81,42 % en LLaMA2-7B frente al 79,69 % de DoRA y el 77,61 % de LoRA; **RoRA** (2025) estabilizó los gradientes hasta el rango $r = 128$, elevando a LLaMA3-8B al 87,3 % y superando a LoRA en +5,7 p.p. sobre Sheared-LLaMA-1.3B podado; **ElaLoRA** (Chang et al., 2025) combinó poda y expansión dinámica de rangos; **LoRAM** (NeurIPS 2025 Spotlight) sustituyó la costosa SVD de PiSSA por bases deterministas de transformada discreta del seno (DST).  
En segundo lugar, optimización sistémica y algorítmica: **LoRAFusion** (septiembre de 2025) optimizó el paralelismo de pipeline y la fusión de kernels para LoRA; **QRPO** (NeurIPS 2025) trasladó el entrenamiento con recompensas absolutas a una regresión fuera de línea con función de partición analítica $Z_q(x) = \beta(\exp(1/\beta) - 1)$; y **LoRA on the Go (LoGo)** (noviembre de 2025) implementó la selección dinámica $\text{top-}k$ de adaptadores al vuelo sin entrenar enrutador, a partir de normas y entropía de activaciones. En tercer lugar, un avance en adaptación no paramétrica: el algoritmo **GEPA** (*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026) combinó reflexión lingüística sobre trazas de error con selección de Pareto de candidatos y superó a GRPO en 6–19 p.p. (hasta un 20 %) utilizando hasta 35 veces menos generaciones (*rollouts*) en tareas multipaso (HotpotQA, HoVer, PUPA).

## **2026–2027: FP4 nativo (NVFP4/MXFP4), codiseño de caché KV, filtrado económico y ajuste fino local**

A finales de 2026, con proyección hacia 2027, el ajuste fino se había consolidado como una pila vertical hardware-software en la que formatos numéricos, kernels de atención, gestión de caché KV y compilación de prompts se diseñan conjuntamente.

### **Formato nativo de 4 bits: NVFP4 frente a MXFP4 y QAT/QAD alineado al despliegue**

La principal transición hardware de 2025–2027 fue el reemplazo de la descuantización por software de QLoRA (NF4 → BF16) por **cómputo W4A4 nativo** en los aceleradores NVIDIA Blackwell (B200/B300), NVIDIA Rubin (las especificaciones del fabricante citan hasta 35 PFLOPS en entrenamiento y 50 PFLOPS en inferencia en NVFP4, 288 GB de HBM4 con ancho de banda declarado de hasta 22 TB/s y estimaciones sectoriales de ~20 TB/s para los primeros lotes; envíos a hiperescaladores desde la segunda mitad de 2026, alquiler masivo en la nube en 2027) y AMD Instinct MI355X / MI455X (432 GB HBM4).  
Ambos formatos industriales codifican los elementos individuales en E2M1 de 4 bits (1 bit de signo, 2 bits de exponente, 1 bit de mantisa —exactamente 16 niveles $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$—), diferenciándose por la granularidad del escalado por bloques:

> * **NVFP4 (NVIDIA):** esquema de dos niveles —una escala E4M3 de 8 bits por cada 16 pesos más una escala global FP32: $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$, lo que da un ancho efectivo de 4 + 8/16 = 4,50 bits/peso—. Según benchmarks del fabricante (NVIDIA Transformer Engine en B300, formas de modelo 5B), NVFP4 acelera un paso completo de entrenamiento 2,03 veces respecto a BF16 (y la multiplicación GEMM pura 3,55 veces).  
> * **MXFP4 (Open Compute Project / AMD / OpenAI):** escala en potencia de dos E8M0 de un nivel ($\hat{W}_i = 2^{p_b} \cdot C_i$) por bloque de 32 pesos —4 + 8/32 = 4,25 bits/peso—. En MXFP4 están cuantizados precisamente los expertos del modelo MoE abierto de OpenAI gpt-oss-120b (117B totales, 5,1B activos) para alojarlo en 80 GB de VRAM. En la entrega de AMD a MLPerf Training v6.1 (MI355X, receta ALTO y kernels FlyDSL), los pesos congelados de la base se cuantizan a MXFP4 una sola vez al cargar, mientras que la rama LoRA se ejecuta directamente en el **epílogo del kernel GEMM**, eliminando escrituras intermedias en HBM y acelerando el entrenamiento de Llama 3.1 8B 1,19 veces (de 86,84 a 72,94 min).

Para eliminar la caída de precisión al desplegar pesos y activaciones de 4 bits se desarrolló en 2026 la clase **Deployment-Aligned QAT/QAD/QARL** (marco **QATFactory**, 2026). La emulación de la aritmética objetivo NVFP4/MXFP4/`Q4_K` permite realizar destilación (QAD) y RL conscientes de la cuantización (QARL) incluso en H100 sin núcleos FP4 hardware, con exportación directa a vLLM, SGLang y llama.cpp. En Qwen3.5-9B, QAD elevó la precisión media del 65,4 % (mejor PTQ) al 68,9 % bajo NVFP4 y del 56,4 % al 66,0 % bajo MXFP4, mientras que NVFP4 QARL aportó +2,7 p.p. de precisión y una aceleración de 1,23× frente a BF16 RL seguido de PTQ (aunque los autores señalaron que LoRA de rango 16, pese a reducir la memoria 2,9×, no cierra por completo la brecha con QAD completo). En reducción del error de cuantización, **FlipQuant** (2026) cerró el 42,5 % de la brecha de perplejidad entre NVFP4 y BF16 frente al 13,3 % de FourOverSix.

### **Nueva oleada de PEFT expresivo y debate científico de 2026**

Las investigaciones de 2026 replantean activamente la propia restricción de bajo rango. **WaveFT** y **SHiRA** (ICLR 2026) entrenan un conjunto disperso de $p$ coordenadas aleatorias en el dominio wavelet de la actualización ($\Delta W = \mathcal{W}^{-1}(C)$), apoyándose en un lema asintótico demostrado: una matriz dispersa aleatoria $n \times n$ con $p = n(\ln n + c_n)$ elementos no nulos cuando $c_n \to \infty$ tiene **rango completo** con probabilidad tendiendo a 1, con latencia nula en inferencia tras la suma. **LR-LoRA** (2026) aplica una no linealidad entrenable $\phi(BA)$ sobre base de funciones sinc desplazadas directamente al producto $BA$ (añadiendo apenas un 0,5–1,0 % de sobrecoste por paso y 0 % en inferencia tras fusionar), alcanzando en LLaMA3-8B (170k) un 88,22 % frente al 87,05 % de ElaLoRA, 85,88 % de AdaLoRA y 85,24 % de LoRA. La revisión *Findings of EMNLP 2026* (Ploner & Akbik) unificó el rango variable en cuatro clases (crecimiento, poda, reasignación, preasignación), y **GDPO** (enero de 2026) introdujo normalización separada de recompensas heterogéneas para un RL multiobjetivo estable.  
Un contrapeso clave a esta carrera de complejidad fue el trabajo crítico de mayo de 2026 **«Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning»**. Sus autores mostraron que LoRA es extremadamente sensible a la tasa de aprendizaje y que, ajustando cuidadosamente los hiperparámetros, LoRA básica reproduce o supera los resultados de la mayoría de las nuevas variantes; el retraso de la estandarización de benchmarks frente al flujo de publicaciones también fue señalado por la revisión de IJSRT (2026). La conclusión práctica hacia 2027 es sobria y estricta: la base sigue siendo una LoRA/DoRA `all-linear` bien ajustada, y las modificaciones especializadas solo se activan ante un estancamiento verificado en validación.

### **Contexto ultralargo, codiseño con caché KV y filtrado económico (2026–2027)**

En contextos de 100K–1M de tokens, la memoria de activaciones y la caché KV se convirtieron en el principal cuello de botella. Según informes sectoriales, la versión de Unsloth (marzo de 2026) con RL en FP8 permitió ejecutar GRPO en Qwen3-8B con longitud de contexto de 110K tokens en una sola H100 (80 GB) y QLoRA en gpt-oss hasta 380K tokens en una sola B200 (192 GB). En la convergencia entre PEFT y compresión de caché KV (KVzip, ChunkKV, DynSplit-KV) surgieron arquitecturas híbridas: **PatchKV** (2026) compensa las pérdidas de una compresión agresiva de la caché KV mediante un parche contextual analítico en los pesos MLP durante el *prefill* (verificado hasta 170K tokens en SCBench); **Multi-LoRA Shared-A KV Caching** (2026) permite a sistemas multiagente con distintos adaptadores compartir una caché KV común gracias a una matriz compartida de compresión $A$; y motores como SGLang (hoja de ruta Q1 2026) y FastLibra unificaron el intercambio en caliente de adaptadores LoRA (incluidas capas MoE) con la gestión de bloques de caché KV.  
Simultáneamente tuvo lugar un duro filtrado económico de los casos de uso de PEFT. La industria abandonó la inyección de nuevos hechos en los pesos mediante LoRA en favor de RAG y herramientas agénticas (en un experimento sobre 48 correcciones contrafácticas, RAG con reindexación instantánea dio un 95,8 % de precisión y un agente con herramientas un 91,7 %). Sin embargo, dos corpus independientes de datos de 2026 trazan la frontera exacta entre evolución de prompts y ajuste fino de pesos:

> * **En tareas acotadas con modelos pequeños (Qwen3 0,6B–4B):** un benchmark controlado sobre 17 tareas (OpenReview, 2026) demostró que el aprendizaje en contexto (ICL) se satura en 25–50 ejemplos, mientras que a partir de ~50 ejemplos etiquetados la LoRA fusionada supera tanto a ICL como a GEPA (sin cadena de razonamiento) en precisión y coste total de propiedad ($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$), alcanzando +66,6 p.p. en edición de texto y enmascaramiento de datos personales (PII). De modo análogo, en el estudio sectorial de Highlighter.ai (2025) sobre clasificadores cerrados, Qwen2.5-7B ajustada logró un 88 % de precisión frente al 31 % de un modelo frontera guiado solo por prompt.  
> * **En tareas agénticas multipaso y tráfico medio:** estimaciones del sector (LLM-Stats, 2026) muestran que, gracias al almacenamiento en caché de prefijos por parte de los proveedores, el umbral de rentabilidad del ajuste fino propio pasó de 10 000 a 50 000–100 000 peticiones al día. Por ello, en 2026–2027 el estándar pasó a ser la cascada híbrida **BetterTogether**: esquema declarativo DSPy → evolución de prompts GEPA/MIPROv2 (o reflexión lineal NPO) → caché de prefijos → destilación/SFT de un modelo compacto (3B–14B) → RLVR (GRPO/DAPO) → reoptimización del prompt sobre los nuevos pesos (+2–5 p.p., mientras que la optimización conjunta discreto-continua **MetaTuner 2026** aventaja al BetterTogether por etapas en otro 10–17 %). Casos industriales del compendio NVIDIA NeMo confirman la economía de este enfoque: CodeRabbit (agosto de 2026) entrenó un enrutador de revisión de código con LoRA SFT de rango 8 + GRPO en menos de 3 horas y 100 \$ (el acuerdo subió del 75,8 % al 80,7 % a la mitad de coste de inferencia), y Atlassian (noviembre de 2026) ajustó Nemotron 3 Nano 4B (SFT+DPO en 5 horas en 1×H200), elevando el F1 de moderación de 0,66 a 0,81 y reduciendo la latencia de 740 a 350 ms.

### **Ajuste fino local y federado en el borde (On-Device / Federated PEFT)**

El fuerte encarecimiento minorista de las GPU discretas de consumo en 2026 (según reseñas de hardware de octubre de 2026, la RTX 5090 con MSRP de 1 999 \$ se vendía en EE. UU. desde 4 300 \$) aceleró la transición del ajuste fino local hacia sistemas con **memoria unificada**: Apple Mac Studio con M5 Ultra (hasta 512 GB a 1,2 TB/s), NVIDIA DGX Spark y mini-PC con Ryzen AI Max+ 395 (128 GB a 273 y 256 GB/s respectivamente). El motor **Apple MLX** (`mlx_lm.lora`) soporta de forma nativa LoRA, DoRA y QLoRA automático sobre checkpoints de 4 bits, permitiendo entrenar adaptadores personales localmente sin enviar datos a nubes externas. En entornos distribuidos y médicos, esta trayectoria se complementa con los protocolos de PEFT federado **Per-FedLoRA** (separación jerárquica de representaciones bajo heterogeneidad entre tareas) y **FedMed-LoRA** (ramas dobles LoRA para adaptación médica privada).

## **Apéndice A: Tablas resumen de puntos de referencia**

A continuación se recopilan las cifras empíricas verificadas procedentes de publicaciones científicas primarias y comparaciones reproducidas (2021–2026). Un guion («—») indica que dicha métrica no figuraba en el protocolo original de la tabla.

### **Tabla A1. Comprensión del lenguaje natural (GLUE): DeBERTaV3-base y RoBERTa-base**

*Fuentes: protocolos AdaLoRA / IncreLoRA / PRILoRA / PiSSA en DeBERTaV3-base (media de 3–5 ejecuciones); comparación GaLore vs LoRA en RoBERTa-base. Para CoLA se reporta la correlación de Matthews; para STS-B, la correlación de Pearson/Spearman; y para las demás tareas, la exactitud (%).*

| Modelo base | Método | Parámetros / Memoria | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | Promedio (Avg) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Ajuste fino completo | 184M | 89,90 | 95,63 | 69,19 | 92,40 | 94,03 | 83,75 | 89,46 | 91,60 | **88,25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1,22M | 90,13 | 95,53 | 68,64 | 91,91 | 94,11 | 84,48 | 89,95 | 91,48 | **88,28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1,18M | 90,33 | 95,61 | 68,77 | 92,04 | 94,29 | 85,20 | 89,46 | 91,54 | **88,41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1,33M | 90,65 | 94,95 | 69,82 | 91,99 | 93,87 | 85,20 | 89,95 | 91,60 | **88,50** |
| **DeBERTaV3-base** | AdaLoRA | 1,27M | 90,76 | 96,10 | 71,45 | 92,23 | 94,55 | 88,09 | 90,69 | 91,84 | **89,46** |
| **DeBERTaV3-base** | IncreLoRA | 1,33M | 90,93 | 96,21 | 71,82 | 92,25 | 94,45 | 88,21 | 91,01 | 91,93 | **89,61** |
| **DeBERTaV3-base** | PiSSA | compar. | — | — | — | — | — | — | — | — | **89,83** |
| **DeBERTaV3-base** | PRILoRA | 1,33M | 90,75 | 96,21 | 72,79 | 92,45 | 94,44 | 89,05 | 92,49 | 91,92 | **90,01** |
| **RoBERTa-base** | Ajuste fino completo | 747M (memoria) | 87,18 | 94,57 | 62,24 | 92,28 | 92,33 | 79,42 | 91,30 | 90,92 | **86,28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (memoria) | 86,82 | 92,89 | 61,38 | 91,29 | 92,18 | 78,70 | 91,07 | 90,57 | **85,61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (memoria) | 87,00 | 94,04 | 60,35 | 91,06 | 92,24 | 79,42 | 92,25 | 90,73 | **85,89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (memoria) | 86,94 | 93,46 | 61,83 | 91,22 | 92,25 | 79,06 | 91,90 | 90,80 | **85,93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (memoria) | 87,17 | 94,38 | 60,06 | 91,11 | 92,20 | 79,78 | 92,01 | 90,82 | **85,94** |

### **Tabla A2. Escala GPT-3 175B, cuantización QLoRA (4 bits) y cuantización extrema de 2 bits (LoftQ)**

*Fuentes: GPT-3 175B; QLoRA 5-shot MMLU (media en LLaMA 7B–65B sobre Alpaca y FLAN v2); 2-bit NF2 LoftQ vs QLoRA en DeBERTaV3-base.*

| Experimento y modelo | Método | Parámetros entrenables / Ancho de bits | Métrica clave 1 | Métrica clave 2 | Métrica clave 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Ajuste fino completo | 175B (100 %) | WikiSQL: 73,8 % | MNLI-m: 89,5 % | VRAM: 1,2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14,2M | WikiSQL: 71,3 % | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3,2M / 20,2M | WikiSQL: 63,1 % / 70,1 % | MNLI-m: 88,6 % / 89,5 % | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40,1M | WikiSQL: 73,2 % | MNLI-m: 91,5 % | +latencia inferencia |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4,7M (0,003 %)** | **WikiSQL: 73,4 %** | **MNLI-m: 91,7 %** | **VRAM: 350 GB (checkpoint 35 MB)** |
| **LLaMA 7B–65B** (media MMLU) | LoRA (base BF16) | base 16 bits | 5-shot MMLU: 53,0 % | VRAM 65B: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (media MMLU) | QLoRA (base FP4) | FP4 4 bits | 5-shot MMLU: 52,2 % | — | — |
| **LLaMA 7B–65B** (media MMLU) | **QLoRA (NF4 + DQ)** | **4,127 bits/peso** | **5-shot MMLU: 53,1 %** | **VRAM 65B: <48 GB** | **Guanaco 65B: 99,3 % ChatGPT** |
| **DeBERTaV3-base** (NF2 2 bits) | Ajuste fino completo | 16 bits (100 %) | MNLI-m/mm: 90,5/90,6 | CoLA: 69,2 | SQuAD F1: 92,8 |
| **DeBERTaV3-base** (NF2 2 bits) | QLoRA ($r = 16 / r = 32$) | NF2 2 bits | MNLI-m: 76,5 / 79,9 | CoLA: no converge (N.A.) | SQuAD F1: 77,6 / 80,2 |
| **DeBERTaV3-base** (NF2 2 bits) | **LoftQ ($r = 16 / r = 32$)** | **NF2 2 bits + SVD** | **MNLI-m: 87,3 / 88,0** | **CoLA: 59,1 / 60,5** | **SQuAD F1: 91,2 / 91,6** |

### **Tabla A3. Punto de referencia de sentido común (Commonsense Reasoning, 8 conjuntos) en la familia LLaMA**

*Fuentes: protocolo unificado 170K Commonsense Reasoning de DoRA, RoRA y la comparación ampliada en LLaMA2-7B de SeMi-LoRA (IJCAI 2026).*

| Modelo | Método | Parámetros | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Promedio (Avg) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (referencia) | — | — | 73,1 | 85,4 | 68,5 | 78,5 | 66,1 | 89,8 | 79,9 | 74,8 | **77,0** |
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

### **Tabla A4. Benchmarks 2024–2026: matemáticas (GSM8K / AIME 2024), adaptadores no lineales (LR-LoRA) y 4 bits nativo (NVFP4 / MXFP4)**

*Fuentes: PiSSA / QPiSSA; LR-LoRA; DAPO; QATFactory (NVFP4 / MXFP4).*

| Categoría y modelo | Métodos comparados | Resultados clave (exactitud, %) |
| :---- | :---- | :---- |
| **Matemáticas GSM8K (LLaMA-3-70B, 4-bit)** | QLoRA vs **QPiSSA** | QLoRA: **81,73 %** → QPiSSA: **86,05 %** (+4,32 p.p., −20 % de error de cuantización) |
| **Matemáticas GSM8K (Gemma-7B, BF16)** | LoRA vs **PiSSA** | LoRA: **74,53 %** → PiSSA: **77,78 %** (+3,25 p.p.) |
| **Matemáticas GSM8K (LLaMA-2-7B, 4-bit comparación PiSSA)** | QLoRA vs LoftQ vs **PiSSA** | QLoRA: **39,80 %**, LoftQ: **40,71 %**, PiSSA: **49,13 %** |
| **Olimpiada AIME 2024 (Qwen2.5-32B)** | GRPO ingenuo vs **DAPO** vs R1-Zero | GRPO: **30 %**, +Filter: **36 %**, +Clip-Higher: **38 %**, +SoftLen: **41 %**, +TokenLoss: **42 %**, **DAPO completo: 50 %** (ref. DeepSeek-R1-Zero: **47 %**) |
| **Aprendizaje de rangos (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77,14 / 81,65**, LoRA: **83,09 / 85,24**, AdaLoRA: **83,50 / 85,88**, ElaLoRA: **84,55 / 87,05**, **LR-LoRA: 85,99 / 88,22** |
| **Aprendizaje de rangos (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78,63 / 81,40**, LoRA: **80,34 / 84,96**, AdaLoRA: **81,45 / 85,35**, ElaLoRA: **82,55 / 86,20**, **LR-LoRA: 83,90 / 87,30** |
| **NVFP4 nativo 4 bits (Qwen3.5-9B, media benchmarks)** | Mejor PTQ vs **QAD (QATFactory)** | PTQ NVFP4: **65,4 %** → QAD NVFP4: **68,9 %** (+3,5 p.p.) |
| **MXFP4 nativo 4 bits (Qwen3.5-9B, media benchmarks)** | Mejor PTQ vs **QAD (QATFactory)** | PTQ MXFP4: **56,4 %** → QAD MXFP4: **66,0 %** (+9,6 p.p.) |

### **Tabla A5. Consumo de memoria (VRAM) y eficiencia computacional**

*Fuentes: cálculo de VRAM estática (pesos + gradientes + estados de AdamW mixto); LLaMA-7B GaLore; LongLoRA; benchmark del fabricante NVIDIA Transformer Engine en B300; entrega de AMD a MLPerf Training v6.1 (MI355X).*

| Configuración y escala | Método | Memoria (VRAM) | Velocidad / Aceleración | Nota |
| :---- | :---- | :---- | :---- | :---- |
| **Modelo 7B** (memoria estática, sin activaciones) | Full FT / LoRA / QLoRA (NF4+DQ) | **112,0 / 14,7 / 4,3 GB** | — | Con activaciones, QLoRA 8B ocupa 10–12 GB (RTX 3090/4090) |
| **Modelo 70B** (memoria estática, sin activaciones) | Full FT / LoRA / QLoRA (NF4+DQ) | **1120,0 / 146,7 / 42,8 GB** | — | Cabe en 1× A100/H100 80 GB o 1× 48 GB (65B) |
| **Preentrenamiento LLaMA-7B C4** (lote 256 tokens) | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58,0 / 46,5 / 22,0 GB** | Rango completo en 1× RTX 4090 | Ahorro de −63,3 % en VRAM total y −82,5 % en estados del optimizador |
| **LLaMA2-7B contexto largo** (32K–65K tokens) | Vanilla LoRA / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25,6–69,8 GB (vs OOM en FFT) | Tiempo: 5,2–52,4 h (vs 39,8–92,5 h) | La proporción de FLOPs de atención en 65K cae del 72,2 % al 39,4 % |
| **NVIDIA B300 (5B GEMM)**, Transformer Engine | BF16 / FP8 (delayed) / **NVFP4** | 4,50 bits/peso (NVFP4) | **1,00× / 1,61× / 2,03×** (paso) | El GEMM puro en NVFP4 alcanza **3,55×** (datos del fabricante) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | v6.0 base / **MXFP4 + epílogo LoRA FlyDSL** | 4,25 bits/peso (MXFP4) | **86,84 → 72,94 min (1,19×)** | Pesos congelados cuantizados una vez; adaptador integrado en GEMM |

```mermaid
flowchart LR
    W1["Oleada 1 (2018–2022): Compresión paramétrica y RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["Oleada 2 (2023–2024): Barrera VRAM, espectro y DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["Oleada 3 (2025–2027): RLVR, FP4 nativo y codiseño — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```

## **Apéndice B: Listados de protocolos de ajuste fino en Python**

A continuación se presentan implementaciones reproducibles de los principales protocolos algorítmicos: desde matemática matricial pura en PyTorch hasta la pila de producción actual de 2025–2026 (Hugging Face PEFT, TRL, DSPy y Apple MLX).

### **Listado B1. Núcleo matemático de LoRA, rsLoRA, PiSSA, OLoRA, DoRA y AdaLoRA en PyTorch**

El módulo reproduce las ecuaciones clave de los capítulos de 2021–2024, incluido el desacoplamiento del gradiente por norma en DoRA (`detach()`), la inicialización espectral PiSSA / factorización QR OLoRA y la regularización de ortogonalidad de AdaLoRA.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """Implementación unificada de LoRA, rsLoRA, inicialización PiSSA/OLoRA y DoRA (con detach de la norma)."""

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
            # PiSSA: las componentes singulares principales pasan a (B, A) y el resto a W_res
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA: factorización QR reducida
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # Inicialización clásica de LoRA (transformación identidad al inicio)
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

        # DoRA: W' = m * (W0 + s*BA) / ||W0 + s*BA||_c (con denominador desacoplado)
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """Fusión del adaptador en una única matriz para latencia nula en inferencia."""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """Parametrización SVD de AdaLoRA: Delta W = P @ diag(Lambda) @ Q con regularización de ortogonalidad."""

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

### **Listado B2. Protocolo de producción QDoRA / rsLoRA / LoRA+ y AdaLoRA en Hugging Face PEFT**

Implementación del estándar actual (`all-linear` + NF4 de 4 bits con doble cuantización + DoRA/rsLoRA + optimizador asimétrico LoRA+, además de la configuración de AdaLoRA con la llamada obligatoria a `update_and_allocate`).

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. Configuración QLoRA (NF4 + Double Quantization + cómputo en BF16)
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

# 2. Configuración QDoRA + rsLoRA en todas las capas lineales (receta "LoRA Without Regret")
# En base BF16 se puede añadir init_lora_weights="pissa_niter_4" para acelerar la convergencia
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

# 3. Optimizador LoRA+ (eta_B = 16 * eta_A) con AdamW paginado de 8 bits
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- Rama alternativa: AdaLoRA con reasignación dinámica del presupuesto de rangos ---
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
# En el bucle de entrenamiento tras optimizer.step() es obligatorio invocar:
# peft_model.update_and_allocate(global_step)
```

### **Listado B3. Protocolo de proyección de gradientes de bajo rango GaLore (PyTorch)**

Implementación capa por capa del algoritmo GaLore: actualización periódica del proyector ortogonal $P_t$ mediante SVD del gradiente y actualización de los momentos de Adam $(M_t, V_t)$ en el espacio comprimido $\mathbb{R}^{r \times n}$.

```python
import torch


class GaLoreAdamStep:
    """Optimizador GaLore mínimo capa por capa para una matriz de pesos W (m <= n)."""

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
            G = G.T  # normalizamos a m <= n

        # 1. Actualización periódica del subespacio mediante SVD del gradiente
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. Proyección del gradiente al espacio compacto R_t = P^T @ G_t
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. Paso de Adam en el espacio comprimido (ahorro de VRAM de estados del optimizador)
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. Retroproyección al espacio completo de pesos y actualización de W
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **Listado B4. Ajuste fino RLVR para habilidades de razonamiento mediante GRPO / DAPO con LoRA (Hugging Face TRL)**

Protocolo vigente de postentrenamiento de 2025–2026: RL sin crítico sobre recompensas verificables con función de pérdida por token `dapo`, recorte asimétrico Clip-Higher y adaptadores de bajo rango en todas las capas lineales.

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """Verificador de la estructura de razonamiento <think>...</think><answer>...</answer>."""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """Verificador determinista de la respuesta final (RLVR)."""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # para RLVR puro son eficaces incluso rangos bajos (r=1..16)
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # tamaño de grupo G
    max_completion_length=2048,
    loss_type="dapo",           # función de pérdida DAPO por token
    epsilon=0.2,                # umbral inferior de recorte
    epsilon_high=0.28,          # Clip-Higher contra el colapso de entropía
    beta=0.0,                   # supresión del modelo de referencia al estilo DAPO
    bf16=True,
    use_vllm=True,              # generación acelerada de grupos mediante vLLM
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

### **Listado B5. Composición de adaptadores: protocolo DARE + TIES-Merging (PyTorch + PEFT)**

Implementación del algoritmo en tres pasos para resolver conflictos de signos (Trim → Elect Sign → Disjoint Merge) con descarte estocástico DARE y ejemplo de llamada en producción a `add_weighted_adapter`.

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # fracción k% de parámetros conservados (Trim)
    dare_drop_rate: float = 0.0,  # si > 0, aplica DARE drop & rescale
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """Implementación de DARE + TIES-Merging para una lista de matrices delta Delta W_i = B_i @ A_i."""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # Paso opcional DARE: descarte aleatorio de una fracción p y reescalado 1/(1-p)
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # Paso 1 (Trim): conservamos el top-k% en valor absoluto y anulamos el resto
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # Paso 2 (Elect Sign): signo dominante según la amplitud total
    elected_sign = torch.sign(stacked.sum(dim=0))

    # Paso 3 (Disjoint Merge): media solo de elementos no nulos coincidentes en signo
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Llamada en producción en Hugging Face PEFT ---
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

### **Listado B6. Pila híbrida 2026–2027: evolución de prompts (`dspy.GEPA`) y ajuste fino local (`mlx_lm.lora`)**

El protocolo final refleja el estándar de doble bucle de 2026–2027: primero compilación no paramétrica de instrucciones con reflexión de Pareto y, cuando se requiere adaptación local confidencial, ejecución de DoRA de 4 bits en Apple Silicon (MLX).

```python
# Parte 1. Compilación de prompts mediante DSPy + GEPA (antes de decidir ajustar pesos)
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """Extrae las entidades estructuradas del documento estrictamente según el esquema."""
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

# Parte 2. Ajuste fino local confidencial QDoRA en Apple Silicon (MLX)
# Se ejecuta localmente sin enviar datos a la nube (base de 4 bits -> QDoRA automático):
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

## **Apéndice C: Matriz de soporte de los métodos de ajuste fino en `basalt`**

Este apéndice compara los mecanismos y protocolos de ajuste fino descritos en esta monografía (2018–2027) con el estado de `basalt` (`main`, `v0.18.0` / olas 12–17) a fecha de 11 de diciembre de 2026. El estado «**admitido**» se asigna únicamente si el mecanismo es accesible a través de un comando CLI registrado, un indicador, una ruta REST, un objetivo `QuantizationTarget` o una herramienta MCP con pesos reales; los prototipos internos sin enlace a CLI/entrenadores, la cobertura parcial o los indicadores experimentales aplazados se marcan como «**parcial**».

La lista de verificación de estas filas para el libro de ejercicios de la segunda monografía se sigue en el issue [#1075](https://github.com/goodmai/basalt/issues/1075) (además del libro de ejercicios de la primera monografía [#816](https://github.com/goodmai/basalt/issues/816)).

### 1. Transferencia clásica, métodos selectivos y reparametrización PEFT (2018–2026)

| Método / mecanismo | Capítulo (año) | Estado en `basalt` | Dónde en `basalt` (símbolos, archivos, issue) |
|---|---|---|---|
| ULMFiT (LR discriminativo, STLR, descongelación gradual) | 2018 | todavía no | Los entrenadores de `basalt` entrenan adaptadores PEFT o filas dispersas de vocabulario en lugar de un modelo completo con programación por capas. |
| Adaptadores aditivos (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | todavía no | Los adaptadores secuenciales y paralelos de cuello de botella no están implementados (en su lugar se usan adaptadores de latencia cero en inferencia). |
| Adaptación selectiva y dispersa (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | parcial | Está implementado el ajuste fino disperso de filas individuales de embedding y `lm_head` ([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)); faltan las máscaras Diff Pruning / FishMask y las ondículas WaveFT. |
| Prefix-Tuning, Prompt Tuning, P-Tuning y (IA)³ | 2021–2022 | todavía no | No están implementados los prefijos continuos entrenables ni los vectores de escalado de activación $l_k, l_v, l_{\text{ff}}$. |
| LoRA y rsLoRA (+ receta *«LoRA Without Regret»*) | 2021, 2023, 2025; B1, B2 | admitido | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` y `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), MCP `train_experts` / `adapter_apply`, importación PEFT con `use_rslora` ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)) y fusión al convertir ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (descomposición en magnitud y dirección) | 2024; B1, B2, B6 | admitido | Paridad completa de entrenamiento, servicio y conversión/fusión (`--adapter-method dora`, `DoRALinear` / `QDoRALinear` FP32 con suelo `1e-8`, norma algebraica sin descuantización, preservación de `globalScale` NVFP4 y `restorable(_:)` en [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (tripletes SVD y presupuesto dinámico de rango) | 2023; B1, B2 | admitido | Programación completa de AdaLoRA (importancia e incertidumbre suavizadas $\bar{I}^{(t)} \cdot U^{(t)}$ según Zhang et al., escalado de rango activo $s \cdot r_{\text{init}} / r_{\text{active}}$, `orthRegWeight`, `tinit`/`tfinal`/`deltaT`) conectada en todos los entrenadores ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)), más importación PEFT `ADALORA` (`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) en [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) y [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) y OFT (adaptación ortogonal) | 2021–2024 | admitido | Completamente admitido mediante `--adapter-method phm \| oft` ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| Inicialización espectral y QR (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025; B1 | admitido | SVD aleatorizada (`pissa`, `--svd-niter`), QR ortogonal (`olora`), SVD de activaciones + redistribución de rangos (`eva`, `--eva-samples`, `--eva-redistribute-ranks`), CorDA orientada al contexto (`corda-ipm`, `corda-kpm` con Woodbury de bajo rango para $d_{\text{in}} > 4096$ y `--corda-protected-prompts`) y DST-II (`loram`, `--loram-energy-select`) para LoRA y DoRA vía `--adapter-init` y `--spectral-export compensated \| svd-compressed \| residual-base` ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)); `--assume-residual-base` y `quant_aligned_init` admitidos en serve y `basalt models convert`. |
| Bases alternativas de bajo rango y no lineales (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | todavía no | No están implementadas las bases aleatorias congeladas (VeRA), la 2D-DFT (FourierFT), los productos de Hadamard (HiRA) ni LR-LoRA no lineal. |
| LoRA+ (paso asimétrico $\eta_B = \lambda \eta_A$) | 2024; B2 | admitido | Completamente conectado en CLI/MCP/Compose v2 (`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)), con checkpoint/reanudación completa en AdamW, Muon, MuonClip y SOAP en [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) y guardas [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore y Q-GaLore (proyección de gradiente de bajo rango) | 2024; B3 | todavía no | No están implementados la proyección SVD de gradientes $P_t^\top G_t$ ni los momentos comprimidos de Adam al estilo del Listado B3. |
| Optimizadores matriciales de adaptadores: Muon, MuonClip y SOAP | 2024–2025 | admitido | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. Ajuste fino consciente de cuantización, FP4 nativo y auditoría de calidad (2023–2026)

| Método / mecanismo | Capítulo (año) | Estado en `basalt` | Dónde en `basalt` (símbolos, archivos, issue) |
|---|---|---|---|
| QLoRA / NF4 (adaptadores sobre base cuantizada y NormalFloat de 4 bits) | 2023; B2 | admitido | Los adaptadores se entrenan y ejecutan sobre bases de 4 bits, `mxfp4` y `nvfp4` ([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), núcleos nativos `nf4:32\|64\|128` ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits` (`QuantizedLRPolicy`); la fusión de adaptadores se realiza mediante decodificación densa ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | admitido | Inicialización residual en streaming vía `--quant-recipe loftq \| qpissa \| ir-qlora` y `--adapter-init loftq \| qpissa \| ir-qlora` ([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), fusión QA-LoRA por grupos sin descuantización (`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IRC en IR-QLoRA ([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)) y carga de adaptadores residuales mediante `--initial-adapter` y `quant_aligned_init` en [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (optimización post-cuantización de códigos y escalas) | 2024 | admitido | `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` en [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift) y [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (transformada de Hadamard por bloques + Flip-Refinement) | 2025–2026 | admitido | Objetivos `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq` y `--experimental-macaq-refine` ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (falsa cuantización STE y entrenamiento alineado al despliegue) | 2024–2026 | parcial | El emulador STE [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) y el servicio de checkpoints QAT preentrenados (p. ej. Gemma 4 QAT) funcionan, pero `--qat-refine` durante la conversión se rechaza actualmente (`unwiredOptions` en [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [#616](https://github.com/goodmai/basalt/issues/616)). |
| 4 bits nativo: NVFP4 y MXFP4 | 2025–2026 | admitido | Integración completa de `nvfp4` y `mxfp4` en [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), importación sin pérdida NVIDIA ModelOpt NVFP4 ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)) y LoRA sobre `nvfp4`/`mxfp4` ([#675](https://github.com/goodmai/basalt/issues/675)). El entrenamiento hardware W4A4 en Blackwell/MI355X queda fuera del alcance de Apple Silicon. |
| e-means (k-means mini-lote EMA para diccionarios y embeddings) | 2026 | parcial | El algoritmo central está implementado en `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) y [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045)); están en curso la integración en MACaQ ([#929](https://github.com/goodmai/basalt/issues/929)), el enlace con LeJEPA ([#930](https://github.com/goodmai/basalt/issues/930)) y la cabeza de clúster ([#937](https://github.com/goodmai/basalt/issues/937)). |
| Suite de calidad (divergencia KL, top-1 y PPL frente a referencia BF16) | 2026 | admitido | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. Alineación por preferencias, destilación y postentrenamiento RL (2022–2026)

| Método / mecanismo | Capítulo (año) | Estado en `basalt` | Dónde en `basalt` (símbolos, archivos, issue) |
|---|---|---|---|
| RLHF con PPO (modelo de recompensa + crítico PPO-ptx) | 2022 | admitido | Entrenador compacto de troncal compartido (`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)): extractor oculto final congelado, `reward_head` Bradley–Terry, sustituto recortado + crítico `value_head` con GAE, acotación KL Schulman `[-20, 20]` y ancla NLL `ppo-ptx` (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO y ADPO | 2023 | admitido | DPO offline mediante `basalt models train --dpo-pairs` ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)) con guardas contra colapso de entropía (`--max-sharpening-tax`, `--min-entropy`), más ADPO segmentado + EMA mediante MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO y RLVR | 2024–2025; B4 | admitido | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134)) implementa Clip-Higher, `DynamicPromptPool`, `loss_type="dapo"` a nivel de token, modelado por sobreextensión y verificadores deterministas (`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, `code` offline `@sha256:`). |
| ORPO, SimPO, KTO, RLOO y GDPO | 2024–2026 | admitido | Pérdidas sin referencia (`ORPO`, `SimPO`) y `KTO` sin emparejar en [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, SFT→SimPO en dos etapas `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)); ventajas normalizadas `RLOO` y multicanal `GDPO` en [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| Destilación de conocimiento y razonamiento (Sequence KD y On-Policy Reverse KL) | 2025 | admitido | `basalt models distill` con `--include-reasoning`, `--filter verify` y `--on-policy` vía `/v1/score` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |

### 4. Composición, cirugía de pesos, codiseño KV y evolución de prompts (2023–2027)

| Método / mecanismo | Capítulo (año) | Estado en `basalt` | Dónde en `basalt` (símbolos, archivos, issue) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT) y MoE-LoRA | 2023–2025; B5 | admitido | `basalt models compose` (`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `moe` con `--moe-shared-a`/`--moe-dataset`), entrenamiento/servicio `--adapter-method moe-lora` y conversión `--moe-fuse-mean`, REST `POST /v1/models/compose`, MCP `adapter_compose` y `train_experts`; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (autoedición de pesos sin gradientes) | 2026 | admitido | Motor experimental v1/v2 (`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit`; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)); Protocol 2, operandos Session-8, compresión de contexto y puente WSC/DKE seguidos en [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074). |
| Audit / Heal Vocab (reparación de filas de tokens no entrenadas) | 2026 | admitido | `basalt models audit-vocab` ([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab` ([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)) y [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (compilador del espacio de pesos `.bwst` y edición `.bwse`) | 2026 | todavía no | Épica arquitectónica [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) e integración [#1074](https://github.com/goodmai/basalt/issues/1074); aún no hay código en `Sources/`. |
| Codiseño de caché KV: LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | todavía no | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift) y los espacios de nombres de adaptadores aislados ([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)) están admitidos, sin parcheo analítico PatchKV ni KV compartido entre múltiples LoRA. |
| Evolución de prompts y cascada BetterTogether (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027; B6 | parcial | No incorpora el optimizador de Pareto nativo `dspy.GEPA`; están implementados el optimizador local [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90)) y los ganchos del motor para el bucle externo `sb-ai-lab/evolution` ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)). |
| Ajuste fino local y federado (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027; B6 | parcial | El entrenamiento local de adaptadores sobre bases cuantizadas en Apple Silicon MLX está completamente admitido en `basalt` y `mlx_lm.lora`; los módulos [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) y [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) no están conectados a CLI/servidor, y Per-FedLoRA y FedMed-LoRA no están implementados. |

### 5. Pareto de cuantización, MACaQ, upcycling, procedencia de artefactos y paridad con pesos reales de las olas 12–17 y `v0.18.0` (2026–2027)

| Método / mecanismo | Capítulo (año) | Estado en `basalt` | Dónde en `basalt` (símbolos, archivos, issue) |
|---|---|---|---|
| Pareto de cuantización en Apple Silicon y calibración de valores atípicos (Quantization Pareto, olas 12–17) | 2026; #1214 | admitido | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, Zero-Swap Watchdog sobre `vm_stat`), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md) y [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Contenedor `.bslt` RFC-001 y procedencia con lockfile (`BSL-301`..`BSL-303`) | 2026; RFC-001 | admitido | Empaquetado de artefactos `.bslt` alineado a 16 KiB y `mmap` sin copia (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) más `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Paridad de modelos y cuantización de las olas 12–17 (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | admitido | `Qwen4` MACaQ + primitivas Metal fusionadas ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`) y `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| Runtime adaptativo y planificación dinámica de topología (`BSL-101..402`) | 2026–2027 | admitido | `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, IR exótico `BSL-401`), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`) y `BSL-202` (`AdaptiveKVScheduler`) aplicando presupuestos UMA cuantizados/adaptados ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Núcleo Metal fusionado de flip `MACaQ` y cuantización 3D MoE / W4A4–W4A8 con pesos reales (`v0.18.0`) | 2026 | admitido | Núcleo Metal fusionado de flip, aceptación invariante a escala, desempate E2M1, destransformación GGUF MoE 3D, bandera `screenMXFP4`, alineación DiT BF16 `preScale` y respaldo W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| Upcycling `PHOTON` Qwen3 QK-Norm y maestría verificable `TS Solver v3 95%` (`v0.18.0`) | 2026 | admitido | Upcycling QK-Norm opcional desde Qwen3 a `PHOTON` con `L=1` `recGen`, ida y vuelta de caché dispersa, orden de capas U-Net e inicialización de puentes ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)), además de **TS Solver v3 95%** (maestría del 95,00 % en 7 categorías `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| Cierres multimodales con pesos reales `v0.18.0` y `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | admitido | Cierres con pesos reales para `Ideogram-4.6-dev`, `LTX-2.5` (DiT 48L + 3D VAE), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` y `Theta-3B`, más reutilización de PromptCache y `ForwardProbe` de `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) en `Qwen4-35B-A3B` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**Total (actualizado olas 12–17 y `v0.18.0`, 2026-12-11): 40 filas — 28 admitidas, 5 parciales, 7 todavía no.**

## **Bibliografía**

El índice bibliográfico incluye **141 fuentes primarias** (artículos científicos, revisiones sistemáticas, informes técnicos y repositorios abiertos de 2018–2027) en los que se apoya el texto de la monografía:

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
