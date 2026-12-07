# Fiche d'étude — Section 3 : Équité (Fairness)

Cette fiche prépare la présentation orale de la section 3 et les questions qui suivent. Elle part de zéro : aucune connaissance préalable de l'équité algorithmique n'est supposée. Code : `notebooks/3_fairness.ipynb` et `notebooks/fairness.py`. Rapport : chapitre 3. Le classifieur étudié est celui de la section 1 (`make_classifier()` dans `common.py`).

## 1. Le problème : un modèle peut discriminer

Un modèle d'apprentissage automatique apprend à partir de données historiques. Si ces données contiennent des inégalités entre groupes de personnes, le modèle les apprend et les reproduit dans ses décisions. On parle de **biais** (**bias**).

L'exemple du cours est **COMPAS**, un logiciel américain qui estime le risque de récidive d'un condamné et que des juges utilisaient. L'organisation de presse ProPublica a comparé ses prédictions à ce qui s'est réellement passé pour plus de 10 000 personnes :
- le logiciel avait le même taux de bonnes détections (**recall**, **true positive rate**) pour les personnes noires et blanches ;
- mais ses erreurs étaient différentes : beaucoup plus de **faux positifs** (classé à haut risque sans récidiver) pour les personnes noires.

ProPublica a conclu à une discrimination ; l'entreprise a répondu que son outil était équitable selon une autre définition. Les deux avaient raison, chacun selon sa définition. **Message clé du cours : il existe plusieurs définitions de l'équité, et elles sont souvent incompatibles.**

### Pourquoi c'est pertinent pour Adult

Notre classifieur prédit si une personne gagne plus de 50 000 dollars par an (`>50K`). Imaginons qu'il serve à accorder un prêt ou à cibler une offre : la prédiction `>50K` est alors le résultat **favorable** (**favourable outcome**). Or, dans les données (recensement américain de 1994), les taux de `>50K` sont très différents selon l'âge et le sexe. Un modèle entraîné sur ces données risque d'accorder le résultat favorable surtout aux hommes plus âgés.

## 2. Le vocabulaire de base

- **Attribut protégé** (**protected attribute**, ou **sensitive attribute**) : une caractéristique sur laquelle on ne doit pas discriminer (sexe, origine, âge…). Ici : **Age** et **Sex**, imposés par l'énoncé.
- **Groupe privilégié** (**privileged group**) : le groupe historiquement avantagé, qui reçoit plus souvent le résultat favorable. Ici `Older` (> 35 ans) et `Male`.
- **Groupe non privilégié** (**unprivileged group**) : l'autre groupe, historiquement désavantagé. Ici `Younger` (≤ 35 ans) et `Female`. Le cours l'appelle aussi **protected group** (groupe protégé).
- **Taux de base** (**base rate**) : la proportion de vrais `>50K` dans un groupe, d'après les étiquettes.
- **Taux de positifs** (**positive rate**, ou **selection rate**) : la proportion de personnes que le modèle **prédit** `>50K` dans un groupe.

Dans le jeu d'entraînement, les taux de base des quatre combinaisons Age × Sex sont :

| Groupe | Taux de base `>50K` |
|---|---|
| Older Male | 43,3 % |
| Older Female | 16,4 % |
| Younger Male | 15,5 % |
| Younger Female | 6,1 % |

Les écarts existent donc **avant** tout modèle.

### Discrimination directe et indirecte (vue juridique du cours)

- **Disparate treatment** (discrimination directe) : traiter les personnes différemment selon l'attribut protégé, intentionnellement.
- **Disparate impact** (discrimination indirecte) : la même règle pour tous, mais un résultat très différent selon le groupe. Exemple du cours : un test d'embauche donné à tout le monde, mais qui élimine surtout un groupe.
- **Affirmative action** (discrimination positive) : favoriser volontairement un groupe historiquement désavantagé.

### Équité de groupe et équité individuelle

- **Group fairness** (équité de groupe) : le groupe non privilégié doit être traité, en moyenne, comme le groupe privilégié. On compare des moyennes de groupes.
- **Individual fairness** (équité individuelle) : deux personnes semblables sur ce qui compte doivent recevoir la même décision.

L'énoncé demande l'**équité de groupe**.

## 3. Les notions d'équité de groupe pour un classifieur

Un classifieur produit un **score** (une probabilité d'être `>50K`), puis applique un **seuil** (**threshold**, ici 0,5) pour décider. Le cours (exemple du prêt, groupes « bleu » et « orange ») présente trois notions :

1. **Equal treatment** (égalité de traitement), aussi appelée **fairness through unawareness** ou « color-blindness » : on ignore l'attribut protégé, même seuil pour tout le monde. Problème : si les scores sont distribués différemment selon le groupe, l'**impact** reste inégal. De plus, d'autres variables (**proxies**) révèlent indirectement le groupe.
2. **Group parity**, aussi appelée **demographic parity** ou **statistical parity** : le **même taux de positifs** dans chaque groupe. Chaque groupe a la même chance d'obtenir le résultat favorable.
3. **Equal opportunity** (égalité des chances) : le **même true positive rate** dans chaque groupe. Parmi les personnes qui « méritent » le résultat favorable (vrai `>50K`), chaque groupe a la même chance d'être bien détecté.

Une variante plus stricte, **equalized odds**, exige aussi le même **false positive rate**.

### Le résultat d'impossibilité (« you cannot have it all »)

Quand les taux de base diffèrent entre les groupes, ces notions ne peuvent pas toutes être satisfaites en même temps. Par exemple, la parité statistique et l'equalized odds sont incompatibles pour tout classifieur dont les prédictions dépendent de la vraie étiquette (seul un classifieur trivial, qui ignore l'étiquette, peut satisfaire les deux). Un classifieur parfait ne satisfait pas non plus la parité : son taux de positifs est égal au taux de base de chaque groupe. COMPAS est un autre cas du même phénomène : ProPublica regardait les taux d'erreur, l'entreprise regardait une autre notion (la calibration des scores), et les deux ne peuvent pas être égales entre groupes en même temps. **Il faut donc choisir une notion et justifier ce choix.**

## 4. Notre métrique : statistical parity difference

### Définition

$$\mathrm{SPD} = P(\hat{y} = 1 \mid \text{non privilégié}) - P(\hat{y} = 1 \mid \text{privilégié})$$

où $\hat{y}$ est la prédiction du modèle (1 = `>50K`).

- **SPD = 0** : parité parfaite.
- **SPD < 0** : le groupe non privilégié reçoit moins souvent la prédiction favorable.
- Exemple : SPD = −0,23 signifie « 23 points de pourcentage de moins ».

Une variante est le **disparate impact ratio** (le rapport des deux taux au lieu de la différence), avec la « règle des 80 % » en droit américain. Nous utilisons la différence, comme dans la séance pratique (`mean_difference`, `statistical_parity_difference` d'aif360).

### Pourquoi ce choix (à savoir expliquer)

1. **La prédiction positive est un avantage.** SPD mesure si chaque groupe l'obtient au même taux, c'est-à-dire l'absence de **disparate impact**.
2. **SPD n'utilise pas les vraies étiquettes.** Sur Adult, les étiquettes reflètent des inégalités historiques de revenu (entre hommes et femmes notamment). L'equal opportunity, elle, prend ces étiquettes comme la vérité à respecter.
3. **C'est la notion que le reweighing vise**, comme dans la séance pratique : la cohérence métrique–méthode est claire.
4. **Facile à auditer** : il suffit des prédictions et du vrai Age/Sex, sans rien savoir du modèle. C'est exactement le rôle de l'auditeur en section 5.

### Deux attributs : séparément et en intersection

Nous calculons SPD :
- pour **Age** (Younger − Older) ;
- pour **Sex** (Female − Male) ;
- pour l'**intersection** Age × Sex (Younger Female − Older Male).

Pourquoi l'intersection ? Un modèle peut sembler équitable pour chaque attribut pris seul, mais injuste pour un sous-groupe défini par les deux. On parle d'**équité intersectionnelle** (**intersectional fairness**) ou de **subgroup fairness**. Le cours en parle sous le nom de **gerrymandering** : la façon de découper les groupes peut cacher ou révéler une discrimination.

**Métrique secondaire** (vérification, pas notre critère) : l'**equal opportunity difference** = TPR(non privilégié) − TPR(privilégié). Elle sert à montrer le conflit entre notions.

## 5. Les trois familles de correction (mitigation)

Le cours distingue trois points d'intervention dans le pipeline données → modèle → résultat :

| Famille | Où ? | Exemples |
|---|---|---|
| **Pre-processing** | sur les données d'entraînement | **reweighing**, modification des étiquettes ou des features |
| **In-processing** | pendant l'entraînement | ajout d'une contrainte d'équité à l'optimisation (ex. adversarial debiasing) |
| **Post-processing** | sur les prédictions | seuils différents par groupe, reranking (vu pour le ranking dans le cours) |

## 6. Notre technique : le reweighing

### Principe

Le **reweighing** (Kamiran et Calders, 2012) ne modifie ni les features ni les étiquettes. Il donne un **poids** (**sample weight**) à chaque ligne d'entraînement :

$$w(g, y) = \frac{P(g)\,P(y)}{P(g, y)}$$

- $g$ : le groupe de la personne ; $y$ : son étiquette.
- $P(g)\,P(y)$ : la fréquence attendue de la combinaison (groupe, étiquette) **si l'étiquette était indépendante du groupe**.
- $P(g, y)$ : la fréquence **observée**.

Une combinaison plus rare que sous l'indépendance reçoit un poids > 1 ; une combinaison trop fréquente, un poids < 1. Après pondération, le **taux de base est le même dans tous les groupes** (24,9 %). La somme des poids reste égale au nombre de lignes.

Ensuite, le modèle s'entraîne en tenant compte des poids : une ligne de poids 4 compte comme 4 lignes identiques dans la fonction de perte. Le `HistGradientBoostingClassifier` accepte ces poids (`clf__sample_weight=w` dans le `Pipeline`).

### Nos poids (groupes Age × Sex, jeu d'entraînement)

| Groupe | Poids si `<=50K` | Poids si `>50K` |
|---|---|---|
| Older Female | 0,90 | 1,52 |
| Older Male | 1,32 | 0,58 |
| Younger Female | 0,80 | **4,08** |
| Younger Male | 0,89 | 1,60 |

Lecture : une jeune femme qui gagne `>50K` compte environ 4 fois ; un homme âgé qui gagne `>50K` compte environ 0,6 fois.

### Pourquoi le reweighing ?

- C'est la technique de la séance pratique du cours, implémentée dans **AI Fairness 360** (**aif360**, IBM), la bibliothèque du cours.
- Simple et transparent : une formule, aucun hyperparamètre.
- Il ne change pas le modèle : le **fair classifier** est exactement `make_classifier()` + des poids. La comparaison avec le classifieur est donc juste (**like for like**).
- Il se réutilise facilement en section 5 (on recalcule les poids à partir des Age/Sex bruités).

### Pourquoi les quatre groupes Age × Sex ?

Si on repondère sur Age seul, l'étiquette devient indépendante de Age mais pas de Sex (et inversement). Repondérer sur les **quatre groupes croisés** rend l'étiquette indépendante de Age, de Sex et de leur combinaison. Nous l'avons vérifié sur le **validation set** (sans toucher au test set) :

| Repondération sur | SPD Age | SPD Sex | SPD Age × Sex | Accuracy |
|---|---|---|---|---|
| rien | −0,250 | −0,195 | −0,382 | 0,865 |
| Age seul | −0,123 | −0,166 | −0,254 | 0,859 |
| Sex seul | −0,228 | −0,095 | −0,281 | 0,862 |
| **Age × Sex** | **−0,103** | **−0,062** | **−0,146** | 0,853 |

## 7. Ce que nous avons fait, étape par étape

Voir `notebooks/3_fairness.ipynb` :

1. Charger les données et le même découpage 70/15/15 que la section 1 (`load_data()`, `split()`).
2. Définir groupes privilégiés / non privilégiés (`PRIVILEGED`, `UNPRIVILEGED` de `common.py`) et afficher les taux de base par groupe.
3. Entraîner **le classifieur** et mesurer SPD sur le **test set** (Age, Sex, intersection), et le comparer aux écarts des vraies étiquettes.
4. Calculer les poids de reweighing (`reweighing_weights()`) et vérifier que le taux de base pondéré est égal (24,9 %) dans les quatre groupes.
5. Choisir les groupes de repondération sur le **validation set** (tableau ci-dessus).
6. Entraîner le **fair classifier** (`fit_fair_classifier()`) et mesurer SPD sur le test set.
7. Vérification secondaire : equal opportunity difference.
8. Comparer les performances (mêmes métriques qu'en section 1) : le compromis équité–précision.
9. Figure : taux de positifs par groupe (`report/figures/3_positive_rates.pdf`).

Les fonctions sont dans `notebooks/fairness.py` : `reweighing_weights`, `fit_fair_classifier`, `statistical_parity`, `equal_opportunity`, `selection_rates`. Elles s'appuient sur aif360 (`Reweighing`, `statistical_parity_difference`, `equal_opportunity_difference`).

## 8. Nos résultats et comment les lire

### Statistical parity difference (test set, 4 525 lignes)

| SPD | Vraies étiquettes | Classifier | Fair classifier |
|---|---|---|---|
| Age (Younger − Older) | −0,243 | −0,232 | **−0,103** |
| Sex (Female − Male) | −0,186 | −0,188 | **−0,082** |
| Age × Sex (Younger F. − Older M.) | −0,366 | −0,358 | **−0,167** |

**Lecture.**
- **Le classifieur n'est pas équitable** au sens de la parité : les jeunes reçoivent la prédiction `>50K` 23 points moins souvent que les plus âgés, les femmes 19 points moins souvent que les hommes, et l'écart entre hommes âgés (40,0 %) et jeunes femmes (4,2 %) est de 36 points.
- Ces écarts sont **presque identiques à ceux des vraies étiquettes** : le modèle apprend et reproduit le biais des données.
- **Le fair classifier divise l'écart par deux environ** pour Age, Sex et l'intersection. L'écart est **réduit, pas supprimé**.

### Pourquoi l'écart ne disparaît pas ?

Le reweighing rend l'**étiquette** indépendante du groupe dans les données pondérées, pas les **prédictions**. Le modèle voit toujours Age et Sex en entrée, et d'autres variables corrélées à la fois au groupe et au revenu (**proxies** : Relationship, Occupation, Education, Hours per week). Les prédictions dépendent donc encore du groupe.

### Taux de positifs par groupe (test set)

| Groupe | Vraies étiquettes | Classifier | Fair classifier |
|---|---|---|---|
| Older Female | 0,167 | 0,118 | 0,159 |
| Older Male | 0,446 | 0,400 | 0,259 |
| Younger Female | 0,080 | 0,042 | 0,092 |
| Younger Male | 0,138 | 0,103 | 0,143 |

**Lecture importante** : les trois autres groupes montent un peu (près de leur taux de base), mais les hommes âgés **descendent fortement** (0,40 → 0,26, bien sous leur taux de base de 0,45). L'essentiel du gain de parité vient donc d'une **baisse pour le groupe privilégié** (**levelling down**), pas d'une hausse pour les autres.

### Compromis équité–précision (fairness–accuracy trade-off)

| Test set | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC AUC | Taux de positifs |
|---|---|---|---|---|---|---|---|
| Classifier | 0,874 | 0,803 | 0,796 | 0,662 | 0,723 | 0,929 | 0,207 |
| Fair classifier | 0,858 | 0,764 | 0,795 | 0,578 | 0,669 | 0,911 | 0,181 |

Le fair classifier perd 1,6 point d'accuracy, 3,8 points de balanced accuracy et 5,3 points de F1. La precision ne bouge pas, mais le recall baisse : le modèle prédit moins souvent `>50K` et rate plus d'hommes âgés à haut revenu (leurs exemples positifs ne comptent plus que 0,6 fois). **L'équité a un coût en performance**, comme annoncé dans le cours (compromis utilité–équité).

### Conflit entre notions : equal opportunity

| Equal opportunity difference | Classifier | Fair classifier |
|---|---|---|
| Age | −0,170 | +0,141 |
| Sex | −0,132 | +0,181 |

Après correction, le signe s'inverse : parmi les vrais `>50K`, les jeunes et les femmes sont maintenant **mieux** détectés que les plus âgés et les hommes, et l'écart pour Sex est même plus grand en valeur absolue (0,181 contre 0,132). Améliorer la parité a dégradé l'equal opportunity : c'est l'illustration concrète du résultat d'impossibilité.

## 9. Limites

- **Un seul découpage**, un seul test set : pas d'intervalle de confiance. Avec 4 525 lignes, un écart de 1 à 2 points n'est pas significatif ; les écarts observés (≈ 10 à 20 points) le sont clairement.
- **Seuil d'âge à 35 ans** : un autre seuil donnerait d'autres groupes et d'autres écarts (problème des attributs continus et du gerrymandering, vu au cours).
- **Correction partielle** : une méthode de **post-processing** (un seuil par groupe) atteindrait la parité exacte, mais avec une perte de précision plus grande et un traitement explicitement différent selon le groupe (disparate treatment).
- **La métrique est un choix de valeurs** : SPD suppose que les écarts dans les étiquettes sont eux-mêmes injustes. Si on les considère légitimes, l'equal opportunity serait plus adaptée.
- **Le reweighing a besoin des vrais attributs protégés** à l'entraînement. Si ces attributs sont bruités pour protéger la vie privée, les poids sont faux : c'est la question de la section 5.

## 10. Lien avec la section 5 (privacy + fairness)

La section 5 doit utiliser **la même métrique et la même méthode**. Elles sont dans `notebooks/fairness.py` :

```python
from common import DEFAULT_EPSILON, FEATURES, load_data, privatize, split
from fairness import fit_fair_classifier, statistical_parity

data = load_data()
p_train, p_val, p_test = split(privatize(data, DEFAULT_EPSILON))
model = fit_fair_classifier(p_train)                  # poids calculés sur les Age/Sex bruités
p_pred = model.predict(p_test[FEATURES])
statistical_parity(data.loc[p_test.index], p_pred)    # auditeur : vrais Age/Sex
```

Chaque fonction lit Age et Sex dans le tableau qu'on lui passe : on peut donc entraîner sur les valeurs bruitées et auditer avec les vraies.

## 11. Questions probables et réponses courtes

1. **Qu'est-ce qu'un attribut protégé ?** Une caractéristique sur laquelle la décision ne doit pas discriminer, ici Age et Sex (imposés par l'énoncé).
2. **Comment avez-vous choisi les groupes privilégiés ?** Ceux qui reçoivent plus souvent `>50K` dans les données : Older et Male. Ce sont aussi les définitions de `common.py`, partagées par toutes les sections.
3. **Pourquoi la statistical parity difference ?** Le résultat `>50K` est favorable ; SPD mesure si chaque groupe l'obtient au même taux (disparate impact). Elle n'utilise pas les étiquettes, qui contiennent des inégalités historiques ; elle est la cible du reweighing ; et un auditeur peut la calculer facilement.
4. **Pourquoi pas l'equal opportunity ?** Elle considère les étiquettes comme justes. Sur Adult, les écarts de revenu entre hommes et femmes reflètent en partie une discrimination passée. Nous la donnons quand même comme vérification.
5. **Que signifie SPD = −0,23 ?** Le groupe non privilégié reçoit la prédiction `>50K` 23 points de pourcentage moins souvent que le groupe privilégié.
6. **Le classifieur est-il discriminant ?** Au sens de la parité, oui (−0,23 pour Age, −0,19 pour Sex). Il reproduit presque exactement les écarts des vraies étiquettes.
7. **Pourquoi ne pas simplement retirer Age et Sex des features ?** C'est la fairness through unawareness. D'autres variables (Relationship, Occupation, Hours per week…) sont des **proxies** du groupe ; l'écart resterait en grande partie. De plus, la section 1 utilise ces attributs : le retirer changerait le modèle.
8. **Comment fonctionne le reweighing ?** Poids $w = P(g)P(y)/P(g,y)$ : on surpondère les combinaisons (groupe, étiquette) sous-représentées par rapport à l'indépendance. Après pondération, le taux de base est le même dans chaque groupe.
9. **Pourquoi repondérer sur Age × Sex et pas chaque attribut séparément ?** Repondérer sur un seul attribut laisse l'autre presque inchangé (validation : Sex −0,166 si on repondère sur Age seul). Les quatre groupes croisés traitent les deux attributs et leur intersection en même temps.
10. **Pourquoi utiliser le validation set ?** Pour choisir la variante sans regarder le test set ; le test set ne sert qu'au résultat final.
11. **Le fair classifier est-il équitable ?** Plus équitable, pas parfaitement : SPD passe de −0,23 à −0,10 (Age), de −0,19 à −0,08 (Sex), de −0,36 à −0,17 (intersection).
12. **Pourquoi l'écart ne tombe-t-il pas à zéro ?** Le reweighing agit sur les étiquettes d'entraînement, pas sur les prédictions ; le modèle utilise encore Age, Sex et leurs proxies.
13. **Combien coûte l'équité ?** −1,6 point d'accuracy, −5,3 points de F1 ; le recall baisse de 0,66 à 0,58.
14. **D'où vient le gain de parité ?** Surtout de la baisse du taux de positifs des hommes âgés (0,40 → 0,26), les autres groupes montent un peu. C'est du « levelling down » : on peut en discuter l'opportunité.
15. **Pourquoi l'equal opportunity difference change-t-elle de signe ?** Pour égaliser les taux de positifs alors que les taux de base diffèrent, le modèle doit détecter proportionnellement plus de vrais `>50K` dans les groupes non privilégiés. Les notions sont incompatibles quand les taux de base diffèrent (résultat d'impossibilité).
16. **Comment atteindre une parité exacte ?** En post-processing : un seuil de décision différent par groupe. Mais cela coûte plus en précision et traite explicitement les groupes différemment (disparate treatment), ce qui peut être illégal. Objection possible : nos deux classifieurs reçoivent déjà Age et Sex en entrée ; la différence est qu'un seuil par groupe impose la décision par une règle explicite selon le groupe.
17. **Quelle bibliothèque avez-vous utilisée ?** AI Fairness 360 (aif360), celle de la séance pratique : `Reweighing` et les métriques de `aif360.sklearn`.
18. **Quel est le lien avec la vie privée (section 5) ?** Le reweighing et l'audit ont besoin de Age et Sex. En section 5, les poids sont calculés sur des valeurs bruitées (randomized response) et l'auditeur mesure la SPD avec les vraies valeurs, avec les mêmes fonctions.
19. **Les résultats sont-ils robustes ?** Un seul découpage, pas d'intervalle de confiance. Mais les effets (10 à 20 points) sont bien plus grands que la variation d'échantillonnage attendue sur 4 500 lignes, et le validation set donne les mêmes tendances.
20. **Équité de groupe ou individuelle ?** De groupe, comme demandé. L'équité individuelle (traiter pareil deux personnes semblables) demanderait une mesure de similarité entre personnes.
