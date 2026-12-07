# Fiche d'étude — Section 1 : Classification

Cette fiche prépare la présentation orale de la section 1 et les questions qui suivent. Elle part de zéro. Code : `notebooks/1_classification.ipynb` (et `notebooks/common.py`). Rapport : chapitre 1.

## 1. De quoi parle-t-on ?

### Le jeu de données Adult

Le jeu de données **Adult** (aussi appelé *Census Income*) vient du recensement américain de 1994. Il a été publié par Becker et Kohavi sur l'**UCI Machine Learning Repository**. C'est un jeu de référence très utilisé pour tester des modèles et, aujourd'hui, pour étudier l'équité (**fairness**).

- 32 561 lignes ; une ligne = une personne.
- 14 attributs (**features**) : âge, type d'employeur (**Workclass**), diplôme (**Education**), métier (**Occupation**), situation familiale (**Relationship**), origine (**Race**), sexe (**Sex**), gains et pertes en capital (**Capital Gain**, **Capital Loss**), heures travaillées par semaine (**Hours per week**), pays d'origine (**Country**), etc.
- Une étiquette (**label**) : le revenu annuel est-il supérieur à 50 000 dollars (`>50K`) ou non (`<=50K`) ?

### La tâche : classification binaire supervisée

- **Apprentissage supervisé** (**supervised learning**) : on apprend à partir d'exemples dont on connaît déjà la bonne réponse (l'étiquette).
- **Classification** : la réponse est une catégorie, pas un nombre continu (ce serait une régression).
- **Binaire** : il n'y a que deux classes. On appelle `>50K` la **classe positive** (codée 1) et `<=50K` la **classe négative** (codée 0).

Le modèle reçoit les attributs d'une personne et renvoie une **probabilité** d'appartenir à la classe positive. Si cette probabilité dépasse un **seuil de décision** (**decision threshold**, ici 0,5), il prédit `>50K`.

Ce modèle s'appelle **« the classifier »** dans tout le projet. Les autres sections (durabilité, équité, vie privée, explicabilité) l'étudient ou le comparent à des variantes. Notre section fixe donc la référence.

## 2. Le prétraitement (preprocessing)

Le **prétraitement** transforme les données brutes en données utilisables par le modèle. Nous reprenons celui de la séance pratique d'explicabilité du cours. Tout est codé une seule fois dans `common.py` (fonction `load_data()`), pour que toutes les sections utilisent exactement les mêmes données.

1. **Colonnes supprimées.**
   - `fnlwgt` : un poids d'échantillonnage du recensement (combien de personnes réelles chaque ligne représente). Il décrit l'enquête, pas la personne.
   - `Education-Num` : c'est le diplôme sous forme de nombre ; même information que `Education`, donc **redondant**.
   - `Marital Status` : recoupe fortement `Relationship`.
2. **Valeurs manquantes.** Elles sont notées `?` (dans Workclass, Occupation et Country). On supprime les 2 399 lignes concernées (7,4 %). Il reste **30 162 lignes**. Hypothèse : ces lignes manquent **au hasard** (**missing at random**). On n'**impute** pas (on ne devine pas la valeur manquante).
3. **Binarisation de l'âge** (**binarization**), demandée par l'énoncé. L'âge devient `Younger` (≤ 35 ans) ou `Older` (> 35 ans). Pourquoi 35 ? C'est le seuil de la séance pratique, et il est proche de l'**âge médian** (37 ans) : les deux groupes sont donc de taille comparable (13 738 Younger, 16 424 Older). Les sections équité et vie privée ont besoin d'un attribut à deux valeurs : groupe privilégié / non privilégié, et **randomized response** sur deux réponses possibles.
4. **Discrétisation des heures** (**binning**). `Hours per week` est découpé en 5 intervalles : PartTime (≤ 25), MidTime (26–39), FullTime (40), OverTime (41–55), Excessive (> 55).
5. **Fusion `Husband`/`Wife` → `Married`** dans `Relationship`. Sinon `Relationship` révélerait directement le sexe, et on ne pourrait pas étudier proprement Sex comme attribut protégé.
6. **Étiquette** : 1 pour `>50K`, 0 pour `<=50K`.

### L'encodage one-hot (one-hot encoding)

Un modèle travaille avec des nombres. Pour une variable **catégorielle** (**categorical**) comme `Race`, on crée une colonne binaire par valeur possible : `Race_White`, `Race_Black`, etc. Pour une personne, une seule de ces colonnes vaut 1, les autres 0. On n'utilise pas un simple numéro (White = 1, Black = 2…), car cela inventerait un ordre qui n'existe pas.

Le modèle utilise **11 attributs** : 9 catégoriels, encodés en one-hot (97 colonnes binaires), et 2 **numériques** (Capital Gain, Capital Loss), passés tels quels (**passthrough**). Le modèle reçoit donc 99 colonnes en entrée.

### Déséquilibre des classes (class imbalance)

Seulement **24,9 %** des personnes gagnent plus de 50K : environ 1 sur 4. Les classes sont **déséquilibrées** (**imbalanced**). Conséquence importante pour l'évaluation (voir section 5).

Le **taux de base** (**base rate**, la part de `>50K`) diffère aussi selon les groupes :

| Groupe | Lignes | Part de `>50K` |
|---|---|---|
| Older | 16 424 | 35,7 % |
| Younger | 13 738 | 12,0 % |
| Male | 20 380 | 31,4 % |
| Female | 9 782 | 11,4 % |

Ces écarts existent déjà dans les données, avant tout modèle. Ils sont le point de départ de la section équité.

## 3. Le découpage train / validation / test

On découpe les données en trois ensembles disjoints (fonction `split()`) :

| Ensemble | Part | Lignes | Rôle |
|---|---|---|---|
| **Training set** | 70 % | 21 113 | entraîner le modèle |
| **Validation set** | 15 % | 4 524 | vérifier / choisir des réglages |
| **Test set** | 15 % | 4 525 | mesurer la performance finale |

Pourquoi trois ensembles ? Un modèle évalué sur ses propres données d'entraînement paraît meilleur qu'il ne l'est : il peut les avoir « apprises par cœur ». C'est le **surapprentissage** (**overfitting**). Le test set n'est jamais vu pendant l'entraînement ni pendant les choix de réglages. Il donne donc une estimation honnête de la performance sur de nouvelles personnes (**généralisation**). Le validation set sert à faire des choix (hyperparamètres, seuil, méthode de mitigation) sans « consommer » le test set.

- **Stratification** (**stratified split**) : le découpage garde la même proportion de `>50K` (24,9 %) dans les trois ensembles. Sans cela, avec un label déséquilibré, un ensemble pourrait avoir par hasard un peu plus ou moins de positifs, et les scores seraient moins comparables.
- **Graine aléatoire fixe** (**random seed** = 1234) : le découpage est **reproductible** ; tout le monde obtient les mêmes lignes.
- Le découpage dépend seulement de l'index des lignes et du label. Le jeu de données privatisé de la section vie privée (Age et Sex bruités) est donc découpé exactement en les mêmes lignes. Les comparaisons entre sections sont équitables.

## 4. Le modèle : gradient boosting

Le classifier est un **`Pipeline`** scikit-learn en deux étapes : (1) l'encodage one-hot, (2) un **`HistGradientBoostingClassifier`**. Le pipeline applique automatiquement le même prétraitement à l'entraînement et à la prédiction.

### Intuition

- Un **arbre de décision** (**decision tree**) pose une suite de questions simples (« Capital Gain > 7 000 ? », « Relationship = Married ? ») et aboutit à une prédiction. Un petit arbre seul est un modèle faible.
- Le **boosting** combine beaucoup de petits arbres **en série**. Chaque nouvel arbre est entraîné pour corriger les erreurs que font les arbres précédents. Techniquement, il suit le **gradient** de la fonction de perte (**loss**), ici la **log-loss** : d'où le nom **gradient boosting** (Friedman, 2001).
- **Histogram-based** : les valeurs d'entrée sont d'abord regroupées en intervalles (histogrammes). L'entraînement est beaucoup plus rapide, comme dans LightGBM.
- La sortie est un score converti en probabilité de `>50K`.

C'est un modèle **ensembliste** (**ensemble**) très performant sur les données tabulaires. Il n'est pas directement interprétable : la section explicabilité le traite comme une **boîte noire** (**black box**).

### Réglages

- **Hyperparamètres** (choisis avant l'entraînement, pas appris) : au plus 300 arbres (`max_iter=300`), profondeur maximale 5 (`max_depth=5`). Ce sont ceux de la séance pratique ; nous ne les avons pas optimisés (pas de **hyperparameter tuning**). L'énoncé demande seulement d'entraîner un classifier.
- **Early stopping** : avec plus de 10 000 lignes, scikit-learn met de côté 10 % du training set en interne. Il arrête d'ajouter des arbres quand la perte sur cette partie ne baisse plus. Ici l'entraînement s'arrête à **227 arbres**. C'est une protection automatique contre le surapprentissage.

### Usage du validation set

Nous ne faisons pas d'optimisation. Nous utilisons le validation set pour **une vérification** : comparer les scores train et validation. L'écart est faible (accuracy 0,876 contre 0,865 ; F1 0,727 contre 0,707). Le modèle ne surapprend donc pas beaucoup. Le validation set reste disponible pour les sections suivantes (par exemple pour choisir une mitigation d'équité).

## 5. Les métriques et nos résultats

### La matrice de confusion (confusion matrix)

Sur le test set (4 525 personnes) :

| | Prédit `<=50K` | Prédit `>50K` |
|---|---|---|
| **Vrai `<=50K`** | **TN** = 3 208 | **FP** = 191 |
| **Vrai `>50K`** | **FN** = 381 | **TP** = 745 |

- **TP** (**true positive**) : gagne > 50K, prédit > 50K.
- **TN** (**true negative**) : gagne ≤ 50K, prédit ≤ 50K.
- **FP** (**false positive**) : prédit > 50K à tort.
- **FN** (**false negative**) : gagne > 50K, mais le modèle ne le voit pas.

### Les métriques

- **Accuracy** = (TP + TN) / total : part de prédictions correctes. **0,8736**.
- **Precision** = TP / (TP + FP) : parmi les personnes prédites `>50K`, combien le sont vraiment ? **0,796** (8 sur 10).
- **Recall** (sensibilité, **true positive rate**) = TP / (TP + FN) : parmi les vraies `>50K`, combien le modèle en trouve ? **0,662** : il en rate environ un tiers (381 sur 1 126).
- **F1-score** : moyenne harmonique de precision et recall, F1 = 2·P·R / (P + R). Elle est élevée seulement si les deux le sont. **0,723**.
- **Balanced accuracy** : moyenne du recall des deux classes. Elle neutralise le déséquilibre. **0,803**.
- **ROC AUC** : la **courbe ROC** trace le true positive rate en fonction du **false positive rate** pour tous les seuils possibles. L'**AUC** (aire sous la courbe) est la probabilité qu'une personne `>50K` tirée au hasard reçoive un score plus élevé qu'une personne `<=50K` tirée au hasard. 0,5 = hasard, 1 = parfait. Elle ne dépend pas du seuil 0,5. **0,929**.

### Pourquoi une baseline ?

Avec 75 % de `<=50K`, un modèle trivial qui répond toujours `<=50K` (**majority-class baseline**, `DummyClassifier`) obtient déjà **0,751** d'accuracy. Mais son recall, sa precision et son F1 valent 0, et son AUC 0,5. L'accuracy seule est donc trompeuse sur un label déséquilibré. Il faut la comparer à cette baseline et regarder aussi precision, recall, F1 et AUC.

### Lecture de nos résultats

| | Accuracy | Bal. acc. | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| Classifier, train | 0,8755 | 0,8058 | 0,7995 | 0,6670 | 0,7273 | 0,9354 |
| Classifier, validation | 0,8647 | 0,7950 | 0,7666 | 0,6563 | 0,7072 | 0,9233 |
| **Classifier, test** | **0,8736** | **0,8027** | **0,7959** | **0,6616** | **0,7226** | **0,9291** |
| Baseline, test | 0,7512 | 0,5000 | 0 | 0 | 0 | 0,5000 |

Message à retenir : le classifier gagne **12 points d'accuracy** sur la baseline et classe très bien les personnes (AUC 0,93). Ses erreurs sont **asymétriques** : il se trompe rarement quand il dit `>50K` (191 FP), mais il manque beaucoup de vrais `>50K` (381 FN). Avec le seuil par défaut 0,5 et une classe positive minoritaire, il penche vers la classe majoritaire. Baisser le seuil augmenterait le recall mais diminuerait la precision : c'est un **compromis** (**trade-off**). Le score de test 0,8736 est très proche de celui de la séance pratique (0,866). C'est la référence des sections suivantes.

## 6. Limites

- **Lignes supprimées** : si les valeurs manquantes ne sont pas aléatoires (par exemple plus fréquentes dans certains groupes), on introduit un **biais de sélection**.
- **Seuils arbitraires** : le seuil d'âge (35) et les intervalles d'heures viennent de la séance pratique, pas d'une étude des données. Binariser l'âge perd de l'information.
- **Une seule estimation** : un seul découpage, sans intervalle de confiance ni validation croisée (**cross-validation**). Le score varierait un peu avec une autre graine.
- **Pas d'optimisation** des hyperparamètres ni du seuil de décision.
- **Attributs sensibles en entrée** : Age, Sex et Race sont utilisés par le modèle. Une bonne performance globale ne dit rien de l'équité entre groupes (section équité).
- **Données anciennes** (1994, États-Unis) : le seuil de 50K et les relations entre attributs ne représentent pas la situation actuelle.

## 7. Questions probables et réponses courtes

1. **Pourquoi binariser l'âge ?** L'énoncé le demande. Les sections équité et vie privée ont besoin d'un attribut à deux valeurs (groupe privilégié, randomized response binaire).
2. **Pourquoi 35 ans ?** Seuil de la séance pratique du cours ; proche de l'âge médian (37), donc deux groupes de taille comparable (45 % / 55 %).
3. **Pourquoi fusionner Husband et Wife ?** Ces valeurs révèlent le sexe. Sans fusion, Relationship serait un **proxy** direct de Sex.
4. **Pourquoi supprimer `fnlwgt` ?** C'est un poids d'échantillonnage de l'enquête, pas une caractéristique de la personne.
5. **Pourquoi supprimer les lignes avec `?` au lieu d'imputer ?** Simplicité et cohérence avec le cours ; seulement 7,4 % des lignes. Limite : biais possible si ce n'est pas aléatoire.
6. **Pourquoi un validation set si on n'optimise rien ?** L'énoncé le demande. Il sert ici à vérifier l'absence de surapprentissage, et il reste disponible pour les choix des sections suivantes sans toucher au test set.
7. **Qu'est-ce que la stratification ?** Garder la même proportion de `>50K` dans train, validation et test (24,9 % partout).
8. **Pourquoi le gradient boosting ?** Modèle de la séance pratique, très performant sur les données tabulaires, rapide, et il gère bien un mélange de variables. Les autres sections réutilisent exactement ce modèle.
9. **Le modèle surapprend-il ?** Peu : train 0,876, validation 0,865, test 0,874. L'early stopping limite aussi le surapprentissage.
10. **Pourquoi ne pas se contenter de l'accuracy ?** Le label est déséquilibré : la baseline « toujours `<=50K` » a déjà 75 % d'accuracy. Precision, recall, F1 et AUC montrent ce que fait le modèle sur la classe minoritaire.
11. **Que signifie une AUC de 0,93 ?** Dans 93 % des paires (une personne `>50K`, une personne `<=50K`), le modèle donne un score plus élevé à la personne `>50K`.
12. **Quelle est la principale faiblesse ?** Le recall (0,66) : un tiers des hauts revenus ne sont pas détectés. On pourrait baisser le seuil, au prix de plus de faux positifs.
13. **Pourquoi l'early stopping s'arrête à 227 arbres et pas 300 ?** La perte sur les 10 % mis de côté ne s'améliorait plus ; ajouter des arbres n'apportait rien.
14. **Les résultats sont-ils reproductibles ?** Oui : graine fixe (1234) pour le découpage et pour le modèle ; tout le code est dans `common.py` et le notebook.
15. **Le modèle est-il équitable ?** Cette section ne le mesure pas. Les taux de base diffèrent déjà fortement (35,7 % contre 12,0 % selon l'âge, 31,4 % contre 11,4 % selon le sexe) ; la section équité l'étudie.
16. **Pourquoi les scores de validation sont-ils un peu plus bas que ceux du test ?** Variation normale d'échantillonnage entre deux ensembles de 4 500 lignes ; l'écart (environ 1 point) n'est pas significatif.
