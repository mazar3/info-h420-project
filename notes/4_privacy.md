# Fiche d'étude — Section 4 : Privacy

Cette fiche prépare l'oral sur la section 4. Le code se trouve dans `notebooks/4_privacy.ipynb` et réutilise `notebooks/common.py`. Le chapitre 4 du rapport reprend les résultats principaux. Pour l'oral, il faut raconter deux expériences à partir du même mécanisme : estimer la taille de quatre groupes et prédire le revenu quand deux attributs sont bruités.

## 1. Que veut-on protéger ?

Dans Adult, chaque ligne représente une personne. Après le nettoyage de la section 1, il reste 30 162 lignes. L'âge est ramené à deux catégories : **Younger** si la personne a 35 ans ou moins, **Older** si elle a plus de 35 ans. L'attribut **Sex** prend les valeurs **Female** et **Male** dans ce jeu de données. Le revenu est une étiquette binaire (**label**) qui vaut 1 pour `>50K` et 0 pour `<=50K`.

La consigne traite Age et Sex comme des **sensitive attributes**. On simule un sondage où l'organisme qui collecte les réponses veut connaître les effectifs par groupe, mais où chacun brouille son âge et son sexe avant de répondre. Le collecteur peut également apprendre à prédire le revenu à partir des réponses brouillées et des autres variables disponibles. Adult est public, ce qui nous donne les vraies réponses pour vérifier la méthode sur les mêmes personnes.

Le **modèle central** (**central differential privacy**) suppose qu'un collecteur de confiance peut recevoir les données d'origine et protéger ce qu'il publie. Le **modèle local** (**local differential privacy**, **LDP**) déplace le bruit chez chaque participant. Le collecteur reçoit déjà une réponse aléatoire. Dans le notebook, les données sont déjà chargées, puis `privatize()` simule ce que donnerait cette collecte locale. Les vraies valeurs nous servent de référence pour l'évaluation.

## 2. Comment le bruit protège-t-il la réponse ?

La séance pratique présente le **randomized response** avec deux lancers de pièce. Au premier lancer, pile veut dire qu'on donne la vraie réponse. Face veut dire qu'on répond selon un second lancer : pile pour la première catégorie et face pour l'autre. Avec deux pièces équilibrées, la vraie réponse est donc donnée avec probabilité $1/2+(1/2)(1/2)=3/4$. Le résultat observé est compatible avec chacune des deux vraies catégories. Le même « Older » peut provenir d'une personne Older ou Younger.

Nous reprenons la version symétrique généralisée du TP. Pour chaque réponse, `common.privatize()` conserve la vraie catégorie avec probabilité $p=e^\varepsilon/(1+e^\varepsilon)$ et donne l'autre catégorie avec probabilité $1-p$. Un tirage suffit, puisqu'il n'y a que deux catégories possibles. Pour une réponse « Older », les probabilités sont $p$ si la personne est Older et $1-p$ si elle est Younger. Le plus grand **rapport de vraisemblance** (**likelihood ratio**) entre deux vraies réponses est $p/(1-p)=e^\varepsilon$. C'est la définition de la protection $\varepsilon$-LDP pour ce mécanisme : la probabilité d'un résultat donné peut changer d'un facteur maximal $e^\varepsilon$ lorsqu'on change la vraie valeur.

$\varepsilon$ est le **budget de confidentialité** (**privacy budget**) d'une réponse. Plus il est petit, plus $p$ se rapproche de 0,5 et plus la réponse ressemble à un tirage à pile ou face. À $\varepsilon=0{,}1$, on conserve une réponse dans 52,5 % des cas. À $\varepsilon=1$, on la conserve dans 73,1 % des cas. Dans le tirage de référence, 26,5 % des réponses Age et 27,2 % des réponses Sex ont changé. Ce sont des fréquences mesurées autour des 26,9 % attendus. À $\varepsilon=5$, la vraie réponse est conservée dans 99,3 % des cas. Cela donne des chiffres proches des données d'origine et une protection plus faible.

Nous faisons deux tirages indépendants par personne, un pour Age et l'autre pour Sex. Les deux réponses concernent la même personne. Par **composition séquentielle** (**sequential composition**), leurs budgets s'additionnent et le couple coûte $2\varepsilon$. Le pire rapport vaut $e^{2\varepsilon}$ quand les deux vraies catégories changent. À $\varepsilon=1$ par attribut, le budget vaut donc 2 par personne. Si on calcule plusieurs statistiques à partir d'une même paire déjà bruitée, ces calculs relèvent du **post-processing**. Si on demande une nouvelle paire de réponses, le budget de la nouvelle collecte s'ajoute. Les répétitions du notebook représentent des collectes alternatives sur des données publiques. Les **random seeds** fixées servent à les reproduire. En collecte réelle, les tirages de la personne resteraient privés.

## 3. Comment retrouver la taille des quatre groupes ?

### Le tableau observé

Une **cross-tabulation** est un tableau à double entrée. Ici les lignes sont les deux classes d'âge et les colonnes les deux valeurs de Sex. Chaque ligne du jeu de données compte une fois, dans une seule cellule. On calcule d'abord le tableau réel avec `pandas.crosstab()`. Puis on applique le même comptage aux réponses aléatoires. Le nombre de personnes reste 30 162. Le bruit les déplace entre cellules.

Le tableau ci-dessous montre l'expérience avec $\varepsilon=1$ et la graine 1234. Les estimations peuvent être décimales. On les affiche à la personne près et on calcule les erreurs relatives avec les valeurs à pleine précision.

| Groupe | Réel | Déclaré | Estimé | Erreur absolue | Erreur relative |
|---|---:|---:|---:|---:|---:|
| Younger/Female | 4 960 | 6 130 | 4 759 | 201 | 4,1 % |
| Younger/Male | 8 778 | 8 320 | 8 957 | 179 | 2,0 % |
| Older/Female | 4 822 | 6 546 | 5 118 | 296 | 6,1 % |
| Older/Male | 11 602 | 9 166 | 11 329 | 273 | 2,4 % |

Les petits groupes peuvent recevoir davantage de personnes qu'ils n'en perdent. Par exemple, le groupe Older/Male comprend 11 602 personnes dans les données réelles. Des membres de ce groupe déclarent un autre âge, un autre sexe, ou les deux. Les autres groupes peuvent aussi déclarer Older/Male. Dans le tableau, 9 166 personnes déclarent Older/Male. Après correction, l'estimation remonte à environ 11 329, soit un écart de 273 personnes. À ce budget, les transferts tendent à rapprocher les nombres des quatre cellules. Ce mouvement est systématique : même si on recommence la collecte de nombreuses fois, les moyennes des nombres déclarés restent décalées. C'est le **biais** (**bias**) des effectifs déclarés.

### Le débiaisage avec la matrice jointe

Pour une réponse, la **transition matrix** $P$ associe une ligne à la vraie catégorie et une colonne à la catégorie déclarée. On lit $p$ dans les deux cellules de la diagonale et $1-p$ ailleurs. On utilise le même $P$ pour Age et pour Sex. Comme les tirages sont indépendants pour un âge et un sexe donnés, la probabilité de déclarer Younger/Female pour une personne Older/Female vaut $(1-p)p$. Le premier facteur correspond au changement d'âge, le second au maintien de Sex.

Le **produit de Kronecker** (**Kronecker product**) $M=P_{\text{Age}}\otimes P_{\text{Sex}}$ donne ces probabilités pour les 16 transitions possibles. On met toujours les quatre cellules dans le même ordre : Younger/Female, Younger/Male, Older/Female, Older/Male. Soit $c$ le vecteur colonne des vrais effectifs et $r$ celui des effectifs déclarés. Le nombre attendu dans chaque cellule déclarée est la somme des effectifs réels pondérés par leurs probabilités de transiter vers cette cellule. Cette somme s'écrit $\mathbb{E}[r]=M^\top c$. La transposée vient du fait que les catégories déclarées sont les colonnes de $M$ et que les comptes sont des vecteurs colonnes.

Pour estimer $c$ on résout $M^\top\hat{c}=r$ avec `numpy.linalg.solve()`. Le calcul utilise uniquement les rapports bruités et la probabilité connue du mécanisme. Les vraies valeurs n'interviennent qu'après, pour mesurer les erreurs. L'**unbiased estimator** est centré sur les vrais comptes : en remplaçant $r$ par son espérance, on obtient $c$. C'est la même idée que dans le TP, où l'on corrigeait la proportion déclarée de personnes dans la catégorie Sales, étendue ici à deux attributs. Une estimation particulière dépend encore des tirages.

## 4. Quelle est la précision des estimations ?

L'erreur signée (**signed error**) vaut « estimé moins réel ». En faisant sa moyenne sur plusieurs expériences, on regarde si l'estimateur tend à surestimer ou sous-estimer une cellule. L'**absolute error** mesure l'écart en personnes sans tenir compte du signe. La **relative error** divise cette taille par l'effectif réel, ce qui permet de comparer des groupes de tailles différentes. Ainsi, une erreur de 200 représente environ 4 % d'un groupe de 5 000 et 2 % d'un groupe de 10 000. L'erreur signée peut être proche de zéro en moyenne même si l'erreur absolue est grande.

Pour chaque budget, le notebook reprend les mêmes 30 162 personnes et relance le mécanisme avec 50 graines. Il mesure les erreurs par cellule. La figure du rapport reprend la moyenne des erreurs relatives des quatre cellules et des 50 tirages en donnant le même poids à chaque cellule. Elle montre deux courbes : les effectifs déclarés et les effectifs estimés après débiaisage. L'axe de l'erreur est logarithmique pour rendre visibles les faibles erreurs et les très grandes sur le même graphique.

- À $\varepsilon=1$, l'erreur relative moyenne passe de **21,09 %** sur les déclarations à **2,78 %** après débiaisage. Les moyennes des erreurs signées par cellule se rapprochent de zéro. L'erreur absolue est d'environ 185 personnes par cellule en moyenne.
- À $\varepsilon=5$, l'erreur moyenne après débiaisage est **0,16 %**. À ce niveau, les déclarations ont déjà peu changé.
- À $\varepsilon=0{,}1$, les quatre effectifs déclarés sont proches de 30 162 / 4 et dépendent peu des vraies réponses. Après débiaisage, l'erreur relative moyenne atteint **187,44 %** et **33,5 %** des estimations sont négatives.

À petit $\varepsilon$, les lignes de la matrice de transition se ressemblent beaucoup. L'inversion amplifie alors fortement un petit écart dans les effectifs déclarés. Quand $p=0{,}5$, ces lignes sont identiques et le système n'a plus de solution unique. Le **débiaisage** (**debiasing**) corrige la moyenne, et la **variance** mesure la dispersion autour de cette moyenne. Remplacer les valeurs négatives par zéro déplacerait la moyenne. On les garde pour mesurer le comportement de l'estimateur. Un effectif négatif dans cette expérience signale une estimation trop incertaine pour être utilisée telle quelle.

## 5. Comment entraîne-t-on « the private classifier » ?

1. `load_data()` charge les données de la section 1. `privatize()` crée une copie avec Age et Sex bruités. Le reste des colonnes et le revenu réel sont conservés.
2. `split()` réutilise le **stratified split** 70/15/15 sur le revenu avec la même graine qu'en section 1. On vérifie les indices et les étiquettes des deux versions dans les trois ensembles. Cela donne les mêmes 21 113 personnes en entraînement, 4 524 en validation et 4 525 en test.
3. `make_classifier()` construit le même **pipeline** que dans la section 1 : encodage **one-hot**, puis **histogram-based gradient boosting**. On ajuste le modèle sur le **private training set**. Dans cette étape, le modèle voit les catégories déclarées pour Age et Sex. La configuration de référence pour la suite du projet est $\varepsilon=1$, graine 1234.
4. On évalue le modèle sur le **private test set** : à l'usage, le collecteur ferait ses prédictions à partir des réponses brouillées. Les revenus de référence sont les mêmes qu'en section 1, ce qui permet une comparaison sur les mêmes personnes. On passe aussi les valeurs réelles de test au modèle privé comme vérification complémentaire dans un scénario où un évaluateur dispose des vrais attributs.

Dans la comparaison principale, la référence est le **classifier** de la section 1, ajusté et évalué avec les vrais attributs. Les deux modèles utilisent les mêmes réglages. L'**accuracy** est la part de bonnes prédictions. Avec seulement 24,9 % de revenus `>50K`, on regarde aussi le **F1 score**, qui combine **precision** et **recall** pour cette classe, et la **ROC AUC**, qui mesure la qualité du classement des scores entre les deux classes.

| Entraînement | Entrées au test | Accuracy | F1 | ROC AUC |
|---|---|---:|---:|---:|
| Réel | Réelles | 0,8736 | 0,7226 | 0,9291 |
| Privé | Privées | 0,8672 | 0,7078 | 0,9213 |
| Privé | Réelles | 0,8692 | 0,7143 | 0,9243 |

Pour le tirage par défaut, le coût mesuré est de **0,64 point** d'accuracy et **0,78 point** de ROC AUC. Un point de pourcentage représente 0,01 sur une métrique entre 0 et 1. À chaque budget, on entraîne et évalue sur cinq tirages des réponses. Le graphique montre les différences moyennes par rapport à la section 1, en points, et une barre d'**écart-type** (**standard deviation**) de chaque côté. Ces barres décrivent la variabilité liée au bruit avec le même split et la même graine de modèle. Pour mesurer la variabilité sur d'autres échantillons, il faudrait changer aussi les personnes du test.

Le compromis **privacy–utility trade-off** se lit différemment selon la tâche. Estimer la table jointe dépend uniquement des deux réponses bruitées et amplifie le bruit quand on les débiaise. Prédire le revenu reste possible avec des attributs comme Education, Occupation ou Capital Gain. Les résultats mesurent la performance sur Adult à split fixé. Ils ne mesurent pas la part du signal portée par chaque attribut. D'autres variables peuvent aussi renseigner sur Age ou Sex : le budget porte sur les deux réponses à autres colonnes fixées. Cette expérience ne fournit pas une garantie de confidentialité pour la ligne entière ou pour la participation au jeu de données.

## 6. Questions probables à l'oral

- **Pourquoi traiter Age et Sex séparément au départ ?** Chaque attribut a deux catégories et peut utiliser le même **binary randomized response** que dans le TP. On combine ensuite les transitions pour estimer les quatre cellules.
- **Quel est le budget à $\varepsilon=1$ ?** 1 par attribut et 2 par personne pour la paire. La **sequential composition** s'applique puisque les deux réponses proviennent de la même personne.
- **À quoi sert le produit de Kronecker ?** Il énumère les probabilités des transitions entre couples. Par exemple, changer Age et garder Sex a une probabilité $(1-p)p$.
- **Pourquoi ne pas utiliser directement le tableau déclaré ?** Sa moyenne est décalée, car le bruit redistribue les personnes entre groupes de tailles différentes. On résout le système de transition pour retrouver des effectifs centrés sur les valeurs réelles.
- **Un estimateur sans biais est-il toujours précis ?** Sa moyenne est correcte. À $\varepsilon=0{,}1$, une collecte unique peut donner des estimations très éloignées, voire négatives, parce que l'inversion amplifie les fluctuations.
- **Quelles données reçoit le modèle privé ?** Il apprend sur Age et Sex bruités, avec les autres attributs et le revenu observés. Au test principal, il reçoit aussi Age et Sex bruités.
- **Pourquoi tester sur les mêmes personnes ?** On garde les mêmes lignes et les mêmes labels dans les deux versions. La comparaison porte sur la randomisation et l'adaptation du modèle à ces réponses, avec un ensemble de test fixé.
- **Pourquoi l'accuracy change-t-elle moins que les effectifs ?** Le classifieur a d'autres prédicteurs. Le tableau Age × Sex se calcule exclusivement à partir des deux attributs bruités.
- **Que protège la LDP dans cette expérience ?** Le mécanisme borne l'information apportée par les deux réponses randomisées. Les attributs inchangés peuvent encore être informatifs et la présence d'une ligne reste observable.
- **Pourquoi cinq entraînements mais 50 comptages ?** Les comptages sont rapides. Cinq entraînements donnent une indication de la dispersion due aux réponses bruitées à coût raisonnable, avec le même split à chaque fois.
