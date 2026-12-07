# Fiche d'étude — Section 2 : Durabilité (Sustainability)

Cette fiche prépare la présentation orale de la section 2 et les questions qui suivent. Elle part de zéro. Code : [`notebooks/2_sustainability.ipynb`](../notebooks/2_sustainability.ipynb), avec le manifeste Impact Framework [`notebooks/2_carbon_aware.yml`](../notebooks/2_carbon_aware.yml), sa sortie [`notebooks/2_carbon_aware_output.yaml`](../notebooks/2_carbon_aware_output.yaml) et les données du réseau électrique [`notebooks/2_grid_intensity_2025-05-15.csv`](../notebooks/2_grid_intensity_2025-05-15.csv). Rapport : chapitre 2.

## 1. Ce que demande l'énoncé

On doit évaluer l'impact environnemental du classifieur (**the classifier**, défini dans `common.py`) avec les standards et outils de la **Green Software Foundation (GSF)** :

1. Mesurer l'énergie **E** consommée, avec l'**Impact Framework** ou un outil Python léger (nous : **CodeCarbon**).
2. Calculer deux scores **SCI** : un pour l'entraînement (**Provider boundary**), un pour l'inférence sur le jeu de test (**Consumer boundary**), en moyennant sur **100 boucles**.
3. Choisir les unités fonctionnelles **R** (par exemple 1 entraînement, 1 000 prédictions) et documenter les hypothèses sur **I** et **M**.
4. Simuler le décalage de l'entraînement dans le temps et/ou dans l'espace (**carbon-aware simulation**) avec le **Carbon Aware SDK** ou des manifestes **Impact Framework**, puis discuter les compromis (**trade-offs**).

## 2. Les notions de base

### Carbone, énergie et puissance

- **CO2e** (**CO2 equivalent**) : on additionne les différents gaz à effet de serre en les convertissant en « quantité de CO2 qui chaufferait autant ». Le méthane, par exemple, pèse environ 28 fois le CO2 sur 100 ans. Dans le cours, on dit souvent simplement « carbone ».
- **Puissance** (**power**, en watts, W) : un débit d'énergie. 1 W = 1 joule par seconde.
- **Énergie** (**energy**, en kWh) : puissance × temps. 1 kWh = 1 000 W pendant une heure = 3,6 millions de joules. Comme nos valeurs sont minuscules, on les affiche en **mWh** : 1 kWh = 1 000 Wh = 1 000 000 mWh. **Attention aux unités** : un facteur 1 000 entre kWh et Wh est l'erreur classique. Dans le notebook, $E$ reste en kWh dans les calculs ; on ne convertit (× 10^6 pour les mWh, × 1 000 pour passer des g aux mg) qu'au moment d'afficher.

### L'intensité carbone du réseau (grid carbon intensity, I)

Produire 1 kWh d'électricité émet plus ou moins de CO2e selon les centrales qui tournent. Le charbon émet environ 820 à 1 000 g/kWh, le gaz environ 490, le nucléaire, l'éolien et le solaire quelques dizaines. **I** (en **gCO2e/kWh**) est la moyenne pondérée du mix électrique. Elle varie :

- **dans l'espace** : la France (nucléaire) et la Suède (hydraulique, nucléaire) sont à environ 20 à 40 g/kWh, la Pologne (charbon) à environ 500 à 600 g/kWh ;
- **dans le temps** : sur une journée ensoleillée, le solaire fait baisser $I$ l'après-midi ; un réseau éolien peut être plus propre la nuit.

On utilise une intensité **location-based**, c'est-à-dire celle du réseau physique où l'on consomme. Les certificats verts et les compensations ne comptent pas.

### Émissions opérationnelles et émissions incorporées

- **Émissions opérationnelles** (**operational emissions**, $O = E \cdot I$) : le carbone de l'électricité consommée pendant l'exécution.
- **Émissions incorporées** (**embodied carbon**, aussi **embedded carbon**) : le carbone émis pour fabriquer, transporter et recycler le matériel, avant même de l'allumer. Pour un laptop, c'est souvent **la majorité** de son empreinte totale.

On répartit le carbone incorporé sur la durée de vie du matériel : c'est l'**amortissement** (**amortization**). Garder un laptop 5 ans au lieu de 4 réduit sa part annuelle de 20 %.

### Le SCI (Software Carbon Intensity)

Le **SCI** est une spécification de la GSF, devenue la norme **ISO/IEC 21031:2024** :

$$\text{SCI} = \frac{(E \cdot I) + M}{R}$$

| Terme | Signification | Unité |
|---|---|---|
| **E** | énergie consommée par le logiciel | kWh |
| **I** | intensité carbone du réseau | gCO2e/kWh |
| **M** | part des émissions incorporées du matériel attribuée au logiciel | gCO2e |
| **R** | unité fonctionnelle (**functional unit**) | par exemple « 1 entraînement » |

Pour **M**, on utilise la formule d'allocation du SCI :

$$M = TE \times \frac{TiR}{EL} \times \frac{RR}{ToR}$$

- **TE** (**Total Embodied emissions**) : carbone incorporé total de la machine ;
- **TiR** (**Time Reserved**) : temps pendant lequel la machine est réservée pour notre tâche ;
- **EL** (**Expected Lifespan**) : durée de vie prévue de la machine ;
- **RR/ToR** (**Resources Reserved / Total Resources**, la **resource share**) : fraction de la machine utilisée (par exemple 4 vCPU sur 32 dans le cloud ; 1 pour un laptop entier).

Trois idées clés du SCI, souvent demandées :

1. **C'est un taux, pas un total.** On divise par $R$. Si l'application a deux fois plus d'utilisateurs, le total double, mais le SCI ne bouge pas si le logiciel n'est pas devenu moins efficace. Analogie du cours : le SCI est la consommation en L/100 km d'une voiture, pas les émissions totales de l'usine.
2. **Pas de compensation** (**offsets**, **RECs**, **PPAs**) : pour réduire le SCI, il faut réellement baisser $E$, $I$ ou $M$.
3. **Trois leviers** du cours : l'efficacité énergétique (**energy efficiency**, réduire $E$), l'efficacité matérielle (**hardware efficiency**, réduire $M$) et la sensibilité au carbone (**carbon awareness**, réduire $I$).

### SCI for AI : Provider et Consumer

La spécification **SCI for AI** de la GSF adapte le SCI aux systèmes d'IA. Elle sépare deux périmètres (**boundaries**) selon qui contrôle quoi :

- **Provider boundary** : celui qui construit le modèle (préparation des données, entraînement, essais ratés, évaluation). Unité typique : par entraînement, par FLOP, par token d'entraînement.
- **Consumer boundary** : celui qui utilise le modèle en production (inférence, serving). Unité typique : par inférence, par token, par requête.

Pour notre classifieur, l'énoncé propose $R$ = **1 entraînement** (Provider) et $R$ = **1 000 prédictions** (Consumer).

### Le calcul carbon-aware (carbon-aware computing)

Il s'agit de faire plus de calcul quand et où l'électricité est propre :

- **décalage temporel** (**temporal demand shifting**) : retarder un travail flexible (entraînement, sauvegardes, CI) jusqu'à une heure où $I$ est bas ;
- **décalage spatial** (**spatial demand shifting**) : l'exécuter dans une région au réseau plus propre ;
- **demand shaping** : adapter la quantité de calcul au carbone disponible (par exemple utiliser un modèle plus petit aux heures « sales »).

### Les outils

- **CodeCarbon** : bibliothèque Python qui estime l'énergie consommée par un bloc de code. `OfflineEmissionsTracker` fonctionne sans internet et donne aussi l'intensité moyenne annuelle d'un pays.
- **Impact Framework (IF)** : outil de la GSF. On décrit les observations et une chaîne de calcul (**pipeline**) de **plugins** dans un fichier YAML, le **manifeste** (**manifest**) ; la commande `if-run` calcule et écrit un manifeste de sortie. C'est un calcul transparent et reproductible.
- **Carbon Aware SDK** : outil de la GSF (Web API et ligne de commande) qui donne l'intensité actuelle ou prévue et la meilleure fenêtre pour lancer un travail. Il s'appuie sur des fournisseurs commerciaux (WattTime, Electricity Maps) qui demandent des clés d'API.

## 3. Ce que nous avons fait, étape par étape

### Étape 1 — Instrumenter le pipeline (mesurer E)

- Machine : **MacBook Air 13 pouces, Apple M4** (10 cœurs, 16 Go de RAM, 256 Go de SSD), en Belgique.
- Outil : CodeCarbon 3.3.3, comme dans la séance pratique du cours.
- **Problème 1 : pas de capteur de puissance accessible.** Sur un Mac Apple Silicon, CodeCarbon ne peut pas lire les capteurs sans droits administrateur. Il estime donc la puissance CPU = (charge CPU) × (puissance de référence), et ajoute un modèle de RAM (3 W ici).
- **Problème 2 : quelle puissance de référence ?** Apple ne publie pas de **TDP** (**Thermal Design Power**) pour la M4. Nous prenons **20 W**, la limite de puissance en pointe (**PL2**) mesurée par Notebookcheck sur ce laptop, qui est aussi la valeur de la table de CodeCarbon pour la M4. Le notebook du cours utilisait 30 W, mais pour une M1 Pro. La limite soutenue (**PL1**) de ce laptop sans ventilateur n'est que d'environ 8 W : notre $E$ est donc plutôt une **estimation haute**.
- **Problème 3 : d'autres programmes tournaient sur le laptop.** Nous utilisons `tracking_mode="process"` : CodeCarbon ne compte que le temps CPU de **notre** processus Python, pas celui des autres programmes.
- **Problème 4 : des tâches trop courtes.** Un entraînement dure environ 1 s et une passe d'inférence environ 25 ms. CodeCarbon échantillonne la puissance périodiquement et une seule exécution serait trop bruitée. Comme demandé, on mesure donc **100 boucles** sous un seul tracker et on divise le total par 100. On fait d'abord un entraînement d'échauffement (**warm-up**), non mesuré, qui fournit aussi le modèle utilisé pour l'inférence.
- Ce qu'on mesure : **entraînement** = `make_classifier().fit(...)` sur 21 113 lignes ; **inférence** = `model.predict(...)` sur les 4 525 lignes de test.

### Étape 2 — Choisir I, M et R

- **I = 149,82 gCO2e/kWh** : moyenne annuelle 2025 du réseau belge, lue dans le tracker hors ligne de CodeCarbon. Ces données viennent d'Ember et de l'Energy Institute, compilées par **Our World in Data**.
- **M** :
  - **TE** : Apple publie un **Product Environmental Report**. Le MacBook Air 13 pouces M4 (256 Go) émet **120 kgCO2e** sur tout son cycle de vie, dont 25 % pour la phase d'utilisation (répartition donnée pour le modèle 15 pouces, supposée identique). On retire cette phase, car l'électricité est déjà comptée dans $E \cdot I$ (sinon on la compterait deux fois) : **TE = 0,75 × 120 = 90 kgCO2e**.
  - **EL = 4 ans** : la période d'utilisation qu'Apple suppose pour les appareils macOS.
  - **RR/ToR = 1** : tout le laptop est réservé pour notre tâche.
  - **TiR** : temps réel (**wall-clock**) mesuré pour une exécution.
- **R** : 1 entraînement (Provider) ; 1 000 prédictions (Consumer). Une passe d'inférence prédit 4 525 lignes, donc $R$ = 4,525 « paquets de 1 000 prédictions ».

### Étape 3 — Calculer les deux scores SCI

Le calcul est fait en Python (fonction `sci_terms`), exactement selon la formule.

### Étape 4 — Simulation carbon-aware avec l'Impact Framework

- **Pourquoi IF et pas le Carbon Aware SDK ?** Le SDK est un service (Web API et ligne de commande) qui interroge des fournisseurs commerciaux avec des clés d'API. L'énoncé autorise les manifestes IF, qui tournent hors ligne : nous utilisons `if-run` version 1.1.1 via `npx`.
- **Données du réseau** : les intensités **heure par heure du 15 mai 2025** de la séance pratique du cours, pour 6 pays. Elles viennent de Fraunhofer ISE **Energy-Charts** (mix de production × facteurs d'émission du GIEC/IPCC 2014) et, pour le Royaume-Uni, de l'API **NESO Carbon Intensity**.
- **Le manifeste** (généré par le notebook) : un composant par pays, avec 24 observations. Chaque observation représente « un entraînement lancé à cette heure-là », avec $E$ et $TiR$ mesurés et le $I$ de l'heure. Le **pipeline** utilise uniquement des plugins intégrés (**builtins**) :
  1. `Multiply` : $O = E \times I$ ;
  2. `SciEmbodied` : $M = TE \times TiR / EL \times$ usage-ratio (usage-ratio = 1 = $RR/ToR$) ;
  3. `Sum` : $O + M$ ;
  4. `Sci` : division par $R$ = 1 entraînement.
- **Vérification** : un composant supplémentaire utilise le $I$ annuel belge. IF retrouve exactement le SCI calculé en Python (un `assert` le vérifie dans le notebook).
- **Hypothèse forte** : le matériel et $E$ restent identiques dans tous les scénarios ; seul $I$ change. « Lancer en France » représente donc le même travail sur une machine équivalente branchée au réseau français, par exemple dans une région cloud.

## 4. Comment lire nos résultats

### Les deux scores SCI (dernière exécution du notebook)

| Étape (boundary) | R | TiR par R | E par R | O | M | SCI |
|---|---|---|---|---|---|---|
| Entraînement (Provider) | 1 entraînement | 1,28 s | 6,11 mWh | 0,916 mg | 0,911 mg | **1,83 mgCO2e / entraînement** |
| Inférence (Consumer) | 1 000 prédictions | 6,0 ms | 0,0298 mWh | 0,0045 mg | 0,0043 mg | **0,0088 mgCO2e / 1 000 prédictions** |

Comment le lire :

- **Ordre de grandeur** : un entraînement émet environ **2 milligrammes** de CO2e. C'est négligeable en absolu (il faut environ 550 entraînements pour atteindre 1 gramme).
- **M ≈ 50 %** du score : le laptop consomme peu (environ 17 W) sur un réseau assez propre. Son « débit » opérationnel (17 W × 149,82 g/kWh ≈ 0,7 mg/s) est proche de son « débit » incorporé (TE/EL = 90 kg / 4 ans ≈ 0,7 mg/s). La fabrication du laptop compte donc autant que l'électricité, quelle que soit la durée du calcul (O et M sont tous deux proportionnels au temps).
- **Point de bascule** (**crossover**) : 1 entraînement ≈ **210 000 prédictions**. Si le modèle sert plus de prédictions que cela, l'inférence domine son empreinte sur son cycle de vie. C'est typique en production.
- **Variabilité** : 4 exécutions du notebook ont donné un SCI d'entraînement entre 1,31 et 1,83 mg et un SCI d'inférence entre 0,0053 et 0,0088 mg. L'ordre de grandeur et la part de $M$ (44 à 50 %) sont stables.

### La simulation carbon-aware (mgCO2e par entraînement)

| Réseau | I moyen (g/kWh) | SCI moyen sur la journée | vs Belgique | Pire / meilleure heure | Gain du décalage temporel |
|---|---|---|---|---|---|
| Pologne | 490,9 | 3,91 | +140 % | 4,77 / 2,92 | 39 % |
| Allemagne | 242,4 | 2,39 | +47 % | 3,03 / 1,72 | 43 % |
| Belgique (local) | 118,1 | 1,63 | — | 1,76 / 1,43 | 19 % |
| Royaume-Uni | 103,3 | 1,54 | −6 % | 1,90 / 1,28 | 33 % |
| Suède | 27,7 | 1,08 | −34 % | 1,12 / 1,06 | 5 % |
| France | 22,8 | 1,05 | −36 % | 1,07 / 1,03 | 4 % |

Trois messages à retenir :

1. **Décalage temporel.** En Belgique, passer de 6 h UTC (pointe du matin, encore peu de solaire) à 16 h UTC (fin du creux de l'après-midi, avec solaire et éolien) réduit $I$ de 39 %, mais le SCI seulement de 19 %, car $M$ ne change pas. Le gain est plus grand quand le réseau varie beaucoup dans la journée (Allemagne, 43 %) et quasi nul en France et en Suède, déjà propres toute la journée. La meilleure heure dépend du réseau : l'après-midi pour les réseaux solaires, la nuit pour le Royaume-Uni (éolien).
2. **Décalage spatial.** Entraîner sur le réseau français ou suédois réduit le SCI de 36 % et 34 % par rapport à la Belgique. Combiner les deux leviers (France à sa meilleure heure contre Belgique à sa pire heure) donne −42 %.
3. **Le plancher du carbone incorporé** (**embodied carbon floor**). De la Belgique à la France, $O$ baisse de 81 % (0,722 → 0,140 mg), mais $M$ = 0,911 mg reste fixe. Sur un réseau propre, $M$ représente plus de 80 % du SCI : aucun décalage ne peut descendre sous ce plancher. Pour le baisser, il faut agir sur le matériel : réduire le temps de calcul (TiR), garder la machine plus longtemps (EL) ou mieux la partager (RR/ToR).

La figure du rapport (`report/figures/2_carbon_aware.pdf`) montre (a) le SCI heure par heure avec la ligne pointillée du plancher $M$, et (b) des barres empilées $O$ (bleu) + $M$ (gris) par pays.

## 5. Limites et hypothèses (à connaître pour la défense)

- **E est estimé, pas mesuré par un capteur.** Le modèle est : charge CPU × 20 W + 3 W de RAM. La puissance réelle d'une M4 sans ventilateur peut descendre vers 8 W en charge prolongée, donc on surestime probablement $E$.
- **Laptop partagé.** Le mode processus ignore les autres programmes, mais ceux-ci ralentissent le nôtre : le temps (donc $M$ et l'énergie de la RAM) augmente, d'où la variabilité entre exécutions.
- **I annuel moyen.** Pour les scores, on utilise une moyenne annuelle et non l'intensité de l'heure exacte de la mesure. La journée du 15 mai 2025 (118 g/kWh en moyenne en Belgique) est plus propre que la moyenne annuelle (150 g/kWh), notamment grâce au solaire de printemps.
- **M** repose sur le rapport Apple (ses propres hypothèses d'ACV, **LCA**), sur une répartition donnée pour le modèle 15 pouces et sur une durée de vie supposée de 4 ans.
- **Une seule journée** de données réseau, de mai : en hiver, le solaire pèse moins et les profils changent.
- **Simulation simplifiée** : dans un vrai cloud, le matériel, le **PUE** (surcoût du datacenter : refroidissement, etc.), le $M$ du serveur et le transfert des données changeraient aussi. Nous ne gardons que l'effet de $I$.
- **Périmètre (boundary)** : on ne compte que le calcul sur le laptop (CPU et RAM), pas le réseau, le stockage, l'écran ni les entraînements ratés ou les réglages d'hyperparamètres.

## 6. Questions probables et réponses courtes

**Q1. Pourquoi deux SCI et pas un seul ?**
Parce que SCI for AI sépare celui qui entraîne (Provider) de celui qui utilise le modèle (Consumer). Ils n'ont pas les mêmes leviers, et l'entraînement se fait une fois alors que l'inférence se répète.

**Q2. Pourquoi moyenner sur 100 boucles ?**
Une exécution dure environ 1 s (entraînement) ou 25 ms (inférence). CodeCarbon échantillonne périodiquement et le démarrage ajoute du bruit. Sur 100 boucles, la mesure est plus stable ; on divise ensuite par 100.

**Q3. Pourquoi `tracking_mode="process"` ?**
D'autres programmes tournaient sur la machine. En mode « machine », leur consommation aurait été attribuée à notre classifieur. En mode « processus », seul le temps CPU de notre processus compte.

**Q4. D'où viennent les 20 W ?**
Apple ne publie pas de TDP. 20 W est la puissance de pointe mesurée par Notebookcheck sur le MacBook Air M4, et c'est aussi la valeur de CodeCarbon pour la M4. C'est une borne plutôt haute (la puissance soutenue est d'environ 8 W).

**Q5. Pourquoi retirer 25 % des 120 kg d'Apple ?**
Ces 25 % correspondent à l'électricité consommée pendant l'utilisation. Elle est déjà dans $E \cdot I$ ; la garder dans $M$ la compterait deux fois.

**Q6. Pourquoi M pèse-t-il autant pour un si petit calcul ?**
$M$ est proportionnel au temps réservé : chaque seconde d'utilisation « consomme » une part de la fabrication du laptop. Avec un réseau assez propre (Belgique), cette part est du même ordre que l'électricité.

**Q7. Pourquoi ne pas avoir utilisé le Carbon Aware SDK ?**
C'est un service qui interroge des fournisseurs commerciaux (WattTime, Electricity Maps) avec des clés d'API. L'énoncé autorise les manifestes Impact Framework, qui tournent hors ligne et sont reproductibles.

**Q8. Que fait concrètement le manifeste IF ?**
Pour chaque pays et chaque heure, il prend $E$, $I$ et $TiR$, puis enchaîne quatre plugins : `Multiply` ($O$), `SciEmbodied` ($M$), `Sum` ($O+M$) et `Sci` (÷ $R$). Un composant de contrôle retrouve le même SCI que le calcul Python.

**Q9. Le décalage carbon-aware vaut-il la peine ici ?**
En pourcentage oui (jusqu'à −42 %), en absolu non : le SCI est d'environ 1,8 mg de CO2e par entraînement et le gain de moins de 1 mg. Le raisonnement compte pour de gros modèles ou des tâches répétées des milliers de fois.

**Q10. Quels sont les compromis (trade-offs) du carbon-aware scheduling ?**
Attendre retarde le résultat ; ce n'est possible que pour des tâches flexibles (entraînement), pas pour l'inférence en temps réel. Changer de région ajoute le transfert des données, des contraintes de protection des données personnelles (Adult contient des données personnelles) et un autre matériel. Il faut aussi des prévisions de $I$, qui peuvent se tromper. Enfin, le gain est plafonné par $M$.

**Q11. Pourquoi l'après-midi est-il plus propre que la nuit en Belgique ?**
Le 15 mai, le solaire (avec l'éolien de l'après-midi) crée un creux d'intensité entre environ 11 h et 16 h UTC. La nuit, il n'y a pas de solaire et les centrales fossiles (gaz) couvrent une plus grande part. Au Royaume-Uni, plus éolien, c'est l'inverse ce jour-là.

**Q12. Comment réduire davantage le SCI ?**
Réduire $E$ et $TiR$ : un modèle plus simple, moins d'itérations, ou entraîner moins souvent. Réduire $M$ : garder le matériel plus longtemps, partager les machines. Réduire $I$ : décaler dans le temps ou l'espace. Les compensations carbone ne comptent pas.

**Q13. Le SCI peut-il baisser alors que les émissions totales augmentent ?**
Oui. Le SCI est un taux par unité fonctionnelle. Si l'usage augmente (plus de prédictions), le total monte même si chaque prédiction devient plus propre : c'est l'**effet rebond** (**rebound effect**) vu au cours.

**Q14. Quelle est la plus grande source d'incertitude ?**
Le modèle de puissance (20 W de référence, pas de capteur) et le partage de la machine. Les valeurs absolues sont des estimations ; les comparaisons relatives (part de $M$, gains des décalages) sont plus fiables.

**Q15. Pourquoi les résultats changent-ils d'une exécution à l'autre ?**
Le temps d'exécution dépend de la charge de la machine. Plus de temps signifie plus d'énergie RAM, plus d'attente CPU entre les threads, et un $M$ plus grand. Sur 4 exécutions, le SCI d'entraînement a varié entre 1,31 et 1,83 mg.
