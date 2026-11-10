# Méthodes par ensemble


## 1. Notions d’ensemble

### 1.1 Principe général

Une **méthode par ensemble** combine plusieurs modèles de base pour produire une décision finale.

```math
\bar h(x\mid\Phi)
=
f\bigl(h_1(x),h_2(x),\ldots,h_L(x)\mid\Phi\bigr)
```

- $x$ : donnée à traiter.
- $h_j$ : modèle de base $j$.
- $L$ : nombre de modèles.
- $f$ : règle qui combine leurs résultats.
- $\Phi$ : paramètres de cette combinaison, comme des poids.

Le théorème du **no free lunch** rappelle qu’aucun algorithme d’apprentissage n’est le meilleur pour tous les problèmes. Combiner des modèles qui ne font **pas les mêmes erreurs** peut donc être utile.

**Idée centrale :** une décision moyenne peut être plus fiable qu’une décision isolée. Elle réduit une partie du bruit et de la variance des modèles individuels.

### 1.2 Comment créer de la diversité ?

On peut entraîner des modèles qui diffèrent par :

| Source de diversité | Exemple |
|---|---|
| Algorithme | Combiner plusieurs familles de classifieurs |
| Hyperparamètres | Changer le nombre de voisins ou la taille d’un réseau |
| Représentation | Utiliser différents capteurs ou sous-ensembles de variables |
| Données d’entraînement | Tirer différents échantillons avec remise : *bagging* |
| Importance donnée aux exemples | Insister sur les exemples difficiles : *boosting* |

**Point important :** plusieurs copies identiques d’un classifieur ne donnent pas une diversité utile.

### 1.3 Théorème du jury de Condorcet

Supposons que chaque membre d’un jury prend une décision binaire correcte avec probabilité $p$. Les votes sont supposés **indépendants et identiquement distribués**.

- Si $p>1/2$, la probabilité qu’une **majorité** décide correctement tend vers $1$ quand le jury devient très grand.
- Si $p<1/2$, ajouter des membres rend la décision majoritaire de moins en moins fiable.
- Si les votes sont fortement liés, la conclusion favorable ne s’applique plus de la même façon.

Pour un nombre impair $L$ de votants, la probabilité d’une majorité correcte est :

```math
P(\text{majorité correcte})
=
\sum_{k=(L+1)/2}^{L}
\binom{L}{k}p^k(1-p)^{L-k}
```

**Lien avec l’apprentissage automatique :** il ne suffit pas d’ajouter des modèles. Les modèles doivent être assez fiables **et** ne pas répéter systématiquement les mêmes erreurs.

### 1.4 Combinaison parallèle ou en série

- **Parallèle :** plusieurs modèles traitent une même entrée; on combine leurs réponses. Exemples : vote, mélange d’experts.
- **En série :** un modèle suivant intervient selon le résultat du précédent. Exemples : cascade de classifieurs et construction séquentielle en boosting.

Les modèles de base n’ont pas besoin d’être excellents individuellement. Des modèles simples et diversifiés peuvent former un ensemble performant.

---

## 2. Votes et combinaison bayésienne

### 2.1 Vote simple et vote pondéré

En **vote simple**, chaque classifieur propose une classe. On retient la classe qui reçoit le plus de votes.

En **vote pondéré**, chaque modèle reçoit un poids $w_j$ :

```math
\bar h(x)=\sum_{j=1}^{L}w_jh_j(x),
\qquad
w_j\geq 0,
\qquad
\sum_{j=1}^{L}w_j=1
```

Pour un vote simple :

```math
w_j=\frac{1}{L}
```

Un poids plus élevé peut exprimer une plus grande confiance dans un modèle.

**Attention à la sortie $h_j(x)$ :**

- Si elle est un **score** ou une **probabilité**, on peut calculer une moyenne pondérée.
- Si elle est seulement un **nom de classe**, on additionne plutôt les poids des modèles qui votent pour chaque classe.

![Modèles parallèles et vote pondéré — diapositive 6](assets/semaine-11/06.png)

### 2.2 Combinaison de modèles bayésiens

Le cours présente une combinaison des probabilités de classe produites par différents modèles :

```math
P(C_i\mid x)
=
\sum_j P(C_i\mid x,M_j)P(M_j)
```

- $M_j$ : modèle $j$.
- $P(C_i\mid x,M_j)$ : probabilité de la classe $C_i$ selon ce modèle.
- $P(M_j)$ : poids attribué au modèle.

Si tous les modèles ont le même poids, $P(M_j)=1/L$, on obtient une **moyenne simple** de leurs probabilités.

**Nuance :** dans une moyenne bayésienne complète, le poids du modèle peut dépendre des données observées. Ici, le cours utilise des poids $P(M_j)$ fixés dans la combinaison.

### 2.3 Pourquoi le vote peut réduire la variance

Pour des sorties $h_j$ indépendantes, de même espérance et de même variance :

```math
\bar h=\frac{1}{L}\sum_{j=1}^{L}h_j
```

On obtient :

```math
\mathbb E[\bar h]=\mathbb E[h_j]
\qquad\text{et}\qquad
\operatorname{Var}(\bar h)
=
\frac{\operatorname{Var}(h_j)}{L}
```

**Lecture :** si les hypothèses sont respectées, augmenter $L$ réduit la variance de la **sortie moyenne** sans changer son espérance.

Pour des modèles qui ne sont pas indépendants :

```math
\operatorname{Var}(\bar h)
=
\frac{1}{L^2}
\left[
\sum_j\operatorname{Var}(h_j)
+
2\sum_{j<i}\operatorname{Cov}(h_j,h_i)
\right]
```

La **covariance** mesure ici à quel point les sorties varient ensemble.

- Covariance positive élevée : la réduction de variance est limitée.
- Covariance faible : la moyenne est plus utile.
- Covariance négative : la réduction peut être encore plus forte.

**Nuance pour le quiz :** ces formules concernent une **moyenne de sorties**. Elles ne garantissent pas que l’erreur de classification d’un vote majoritaire soit exactement divisée par $L$.

---

## 3. Matrices de décision et codes à correction d’erreurs

### 3.1 Représenter les classes par des codes

Pour un problème à $K$ classes, une matrice $W$ peut associer un **code** à chaque classe :

- Une **ligne** représente une classe.
- Une **colonne** représente un classifieur binaire.
- $+1$ et $-1$ indiquent les deux côtés d’une décision binaire.
- Dans certaines constructions, $0$ indique que cette classe est ignorée par le classifieur.

On combine les réponses des classifieurs pour choisir la classe dont le code correspond le mieux à la réponse observée.

### 3.2 Un contre tous

Avec quatre classes et quatre classifieurs, chaque classifieur distingue **une classe de toutes les autres** :

```math
W=
\begin{bmatrix}
+1&-1&-1&-1\\
-1&+1&-1&-1\\
-1&-1&+1&-1\\
-1&-1&-1&+1
\end{bmatrix}
```

Cette représentation est simple. Toutefois, les codes de deux classes ne diffèrent qu’à **deux positions**. Une seule réponse erronée peut donc créer une ambiguïté.

![Matrice « un contre tous » — diapositive 10](assets/semaine-11/10.png)

### 3.3 Un contre un

Une autre approche entraîne un classifieur pour **chaque paire de classes**.

Le nombre de classifieurs est :

```math
L=\frac{K(K-1)}{2}
```

Pour $K=4$, il faut $L=6$ classifieurs.

Une entrée $0$ dans la matrice signifie que la classe n’est pas concernée par la décision de la paire. La méthode ajoute de la redondance : une erreur d’un classifieur ne crée pas nécessairement une égalité entre les classes.

**Coût :** le nombre de comparaisons croît quadratiquement avec $K$.

![Matrice des décisions par paires — diapositive 11](assets/semaine-11/11.png)

### 3.4 Codes à correction d’erreurs (CCE)

Les CCE attribuent à chaque classe un code binaire **assez différent** des codes des autres classes.

La **distance de Hamming** entre deux codes est le nombre de positions où ils diffèrent. Si la distance minimale entre tous les codes est $d$, un décodage par le code le plus proche peut corriger jusqu’à :

```math
\left\lfloor\frac{d-1}{2}\right\rfloor
```

erreurs de classifieurs binaires.

**Exemple du cours :** $K=4$, $L=9$ et distance minimale $d=5$. On peut alors corriger jusqu’à :

```math
\left\lfloor\frac{5-1}{2}\right\rfloor=2
```

erreurs.

Le cours indique qu’avec $K$ classes, il existe $2^{K-1}-1$ partitions binaires distinctes possibles, si l’on considère équivalentes une séparation et son inverse.

**Limites :**

- Certaines séparations binaires entre classes sont plus difficiles que d’autres.
- Allonger les codes augmente le nombre de classifieurs à entraîner.
- Un score ramené dans $[0,1]$ n’est pas automatiquement une probabilité **calibrée**.

![Exemple de codes avec distance minimale de Hamming — diapositive 12](assets/semaine-11/12.png)

---

## 4. Bagging, sous-espaces aléatoires et forêts aléatoires

### 4.1 Bagging

Le **bagging** entraîne plusieurs modèles sur des jeux de données légèrement différents, puis combine leurs prédictions.

Pour construire le jeu $X_j$ d’un modèle :

1. Partir d’un jeu d’entraînement de $N$ exemples.
2. Tirer $N$ exemples **avec remise**.
3. Entraîner le modèle $h_j$ sur ce nouveau jeu.
4. Répéter pour les autres modèles.

**Avec remise** signifie qu’un exemple peut apparaître plusieurs fois dans un jeu $X_j$, tandis qu’un autre peut en être absent.

Le bagging est surtout utile avec un algorithme **instable** : une petite modification des données change sensiblement le modèle obtenu. Cette instabilité correspond souvent à une variance élevée, que la combinaison peut réduire.

### 4.2 Sous-espaces aléatoires

La méthode des **random subspaces** crée de la diversité en choisissant différents **sous-ensembles de caractéristiques** pour entraîner les modèles.

**Distinction à retenir :**

- **Bagging :** échantillonne les **observations**.
- **Random subspaces :** échantillonne les **variables**.

On peut utiliser les deux méthodes ensemble.

### 4.3 Arbres de décision

Un arbre divise récursivement l’espace des données :

- Chaque **nœud** effectue un test.
- Chaque **branche** correspond à une issue du test.
- Chaque **feuille** produit une prédiction.

L’arbre est généralement construit de haut en bas avec un critère de séparation, comme l’**entropie**. L’**élagage** retire certaines branches pour limiter la surspécialisation.

Un arbre seul est souvent **interprétable**, mais il peut avoir une **variance élevée** : de petites différences dans les données peuvent produire un autre arbre.

![Arbre et régions qu’il définit dans l’espace — diapositive 15](assets/semaine-11/15.png)

### 4.4 Forêt aléatoire

Une **forêt aléatoire** combine plusieurs arbres diversifiés :

- Chaque arbre est entraîné sur un échantillon issu du **bagging**.
- Lors de la construction des nœuds, on considère des **sous-ensembles aléatoires de variables**.
- On combine ensuite les prédictions des arbres.

**Effet recherché :** garder la capacité des arbres à représenter des relations complexes, tout en réduisant la variance par combinaison.

Quand les arbres sont en fort désaccord, cela indique une plus grande incertitude de l’ensemble. Ce désaccord est un **indicateur**, pas nécessairement une probabilité de confiance calibrée.

---

## 5. Boosting et AdaBoost

### 5.1 Bagging contre boosting

| Question | Bagging | Boosting |
|---|---|---|
| Comment créer la diversité ? | Échantillons aléatoires | Accent sur les erreurs ou résidus précédents |
| Comment entraîner les modèles ? | Largement en parallèle | En séquence |
| Quel problème vise-t-on surtout ? | Réduire la variance | Améliorer progressivement la prédiction |
| Exemple | Forêt aléatoire | AdaBoost |

Le **boosting** ajoute activement de nouveaux modèles pour traiter les cas difficiles des modèles précédents.

### 5.2 Première méthode de boosting présentée dans le cours

La diapositive 17 décrit une procédure à **trois classifieurs** :

1. Diviser les données en trois jeux $X_1$, $X_2$ et $X_3$.
2. Entraîner $h_1$ avec $X_1$.
3. Utiliser les erreurs de $h_1$ sur $X_2$ pour former un nouveau jeu, puis entraîner $h_2$.
4. Repérer sur $X_3$ les exemples où $h_1$ et $h_2$ ne sont pas d’accord, puis entraîner $h_3$.
5. À l’évaluation, utiliser $h_3$ pour départager $h_1$ et $h_2$ lorsqu’ils ne sont pas d’accord.

Cette procédure sépare les données en plusieurs parties. Le cours souligne donc qu’elle demande un **grand jeu de données**.

### 5.3 AdaBoost : idée principale

**AdaBoost** réutilise le même jeu de données, mais change le **poids des exemples** à chaque itération.

- Un exemple mal classé devient relativement plus important.
- Un exemple bien classé devient relativement moins important.
- Le modèle suivant se concentre ainsi davantage sur les erreurs du modèle précédent.

En classification binaire, un **weak learner** doit obtenir une erreur pondérée **inférieure à $1/2$** : il doit faire mieux qu’un choix aléatoire équilibré.

Une **souche de décision** (*decision stump*) est un weak learner courant. Elle teste une seule variable avec un seul seuil :

```math
h(x\mid\theta,\upsilon,\gamma)
=
\operatorname{sgn}\bigl(\theta(x_\gamma-\upsilon)\bigr)
```

- $\gamma$ : variable testée.
- $\upsilon$ : seuil.
- $\theta\in\{-1,1\}$ : sens de la décision.

Pour trouver un seuil candidat, on peut trier les valeurs d’une variable et examiner les **milieux entre valeurs consécutives**. On retient la variable, le seuil et le sens qui minimisent l’erreur pondérée.

### 5.4 Algorithme AdaBoost du cours

Soit $p_j^t$ le poids de l’exemple $t$ à l’itération $j$.

**Initialisation :**

```math
p_1^t=\frac{1}{N}
```

**Erreur pondérée du classifieur $h_j$ :**

```math
\epsilon_j
=
\sum_{t=1}^{N}
p_j^t\,
\mathbf 1\bigl[h_j(x^t)\neq r^t\bigr]
```

Si $\epsilon_j>0,5$, la version présentée dans le cours arrête la construction de l’ensemble.

On calcule ensuite :

```math
\beta_j=\frac{\epsilon_j}{1-\epsilon_j}
```

Avant normalisation, les nouveaux poids sont :

```math
q_j^t=
\begin{cases}
\beta_jp_j^t,&\text{si }h_j(x^t)=r^t,\\
p_j^t,&\text{sinon.}
\end{cases}
```

Puis :

```math
p_{j+1}^t
=
\frac{q_j^t}{\sum_s q_j^s}
```

Si $\epsilon_j<0,5$, alors $\beta_j<1$. Le poids d’un exemple **bien classé** baisse donc par rapport à celui d’un exemple **mal classé**.

Chaque classifieur reçoit dans le vote final le poids :

```math
\alpha_j
=
\log\left(\frac{1}{\beta_j}\right)
=
\log\left(\frac{1-\epsilon_j}{\epsilon_j}\right)
```

Plus son erreur pondérée est faible, plus son vote compte.

**Pour des sorties binaires $h_j(x)\in\{-1,+1\}$**, le cours écrit un score de la forme :

```math
\bar h(x)=\sum_{j=1}^{L}\alpha_jh_j(x)
```

La classe prédite est alors obtenue à partir du **signe** du score. Selon la convention utilisée, certaines présentations d’AdaBoost incluent un facteur $1/2$ dans $\alpha_j$; cela ne change pas le signe du vote final si tous les poids reçoivent le même facteur.

![Poids, erreur et vote final dans l’algorithme AdaBoost — diapositive 21](assets/semaine-11/21.png)

### 5.5 Comment lire les graphiques du cours

Le graphique de la diapositive 20 distingue trois erreurs :

- **Erreur pondérée du weak learner courant :** peut monter vers $0,5$, car les exemples deviennent plus difficiles.
- **Erreur d’entraînement de l’ensemble :** peut continuer à diminuer.
- **Erreur de test de l’ensemble :** peut aussi diminuer, mais cela n’est pas garanti sur tous les problèmes.

La diapositive 22 montre plusieurs souches successives : chaque nouvelle souche contribue à une frontière de décision finale plus complexe.

![Évolution illustrative des erreurs avec AdaBoost — diapositive 20](assets/semaine-11/20.png)

![Construction progressive de la frontière de décision — diapositive 22](assets/semaine-11/22.png)

### 5.6 Marges

La **marge** mesure à quel point le vote favorise la bonne classe plutôt que les autres. Une décision prise avec une faible marge est fragile : une petite variation peut changer la classe prédite.

AdaBoost accorde plus d’importance aux exemples difficiles et peut augmenter leurs marges. Le cours associe les **larges marges** à une meilleure généralisation.

**Variante mentionnée :** LPBoost optimise les poids des classifieurs par programmation linéaire et présente des liens avec les SVM.

---

## 6. Gradient boosting

### 6.1 Construire le modèle par additions successives

Le **gradient boosting** construit un modèle $F_j$ en ajoutant un nouveau modèle $h_j$ à chaque étape :

```math
F_j(x)=F_{j-1}(x)+\gamma_jh_j(x)
```

- $F_{j-1}$ : prédiction de l’ensemble avant l’étape $j$.
- $h_j$ : nouveau modèle entraîné pour améliorer cette prédiction.
- $\gamma_j$ : poids du nouveau modèle.

Le processus est **séquentiel** : le prochain modèle dépend des erreurs de l’ensemble actuel.

### 6.2 Cas de l’erreur quadratique

En régression, considérons la perte :

```math
E=
\frac{1}{2}
\sum_{i=1}^{N}
\bigl(r_i-F(x_i)\bigr)^2
```

Le **gradient négatif** de la perte par rapport à la prédiction sur l’exemple $i$ est :

```math
-\frac{\partial E}{\partial F(x_i)}
=
r_i-F(x_i)
```

C’est le **résidu** :

```math
\epsilon_i=r_i-F(x_i)
```

**Conséquence :** avec l’erreur quadratique, le nouveau modèle cherche à prédire ce qui manque encore à l’ensemble. Le résultat ajouté sert de **correction**.

![Nouveaux modèles entraînés sur les résidus successifs — diapositive 25](assets/semaine-11/25.png)

### 6.3 Cas d’une perte générale : pseudo-résidus

Pour une autre fonction de perte $\mathcal L$, le résidu ordinaire $r_i-F(x_i)$ n’est pas toujours la bonne direction. On utilise alors le **pseudo-résidu** :

```math
\epsilon_{j,i}
=
-
\left.
\frac{\partial\mathcal L(r_i,F(x_i))}
{\partial F(x_i)}
\right|_{F=F_{j-1}}
```

Il indique comment modifier la prédiction actuelle pour réduire la perte sur l’exemple $i$.

**Algorithme à retenir :**

1. Choisir une prédiction initiale constante $F_0$ qui minimise la perte.
2. Calculer les pseudo-résidus de tous les exemples.
3. Entraîner $h_j$ pour prédire ces pseudo-résidus.
4. Choisir $\gamma_j$, par exemple en minimisant la perte après l’ajout de $h_j$.
5. Mettre à jour $F_j(x)=F_{j-1}(x)+\gamma_jh_j(x)$, puis répéter.

**Exemple :** pour l’erreur quadratique, $F_0$ est la **moyenne des valeurs cibles** si l’on cherche une seule constante.

### 6.4 Gradient boosting d’arbres

Un arbre divise l’espace en régions $R_{\ell,j}$, associées à ses feuilles. On peut représenter sa sortie ainsi :

```math
h_j(x)
=
\sum_{\ell=1}^{J_j}
b_{\ell,j}\mathbf 1_{R_{\ell,j}}(x)
```

- $J_j$ : nombre de feuilles.
- $b_{\ell,j}$ : valeur prédite dans la région $\ell$.
- $\mathbf 1_{R_{\ell,j}}(x)$ : vaut $1$ si $x$ est dans cette région, sinon $0$.

Plutôt que d’utiliser un seul poids $\gamma_j$ pour tout l’arbre, on peut choisir une **correction propre à chaque feuille** :

```math
F_j(x)
=
F_{j-1}(x)
+
\sum_{\ell=1}^{J_j}
\gamma_{\ell,j}\mathbf 1_{R_{\ell,j}}(x)
```

La taille de la correction peut ainsi varier selon la région de l’espace d’entrée.

### 6.5 XGBoost et LightGBM

Le cours présente deux variantes du gradient boosting d’arbres :

| Variante | Accent principal dans le cours |
|---|---|
| **XGBoost** | Régularisation, passage à grande échelle, calcul distribué et objectifs configurables |
| **LightGBM** | Vitesse et faible consommation de mémoire sur de gros jeux avec beaucoup de variables |

### 6.6 AdaBoost contre gradient boosting

| Question | AdaBoost présenté dans le cours | Gradient boosting |
|---|---|---|
| Sur quoi se concentre le nouveau modèle ? | Exemples devenus plus importants après des erreurs | Pseudo-résidus de la perte actuelle |
| Qu’est-ce qui change à chaque étape ? | Les poids des exemples | Les corrections apportées aux prédictions |
| Quelle perte peut-on utiliser ? | Règle propre à l’algorithme présenté | Différentes fonctions de perte différentiables |
| Comment ajoute-t-on un modèle ? | Vote pondéré | Addition d’une correction à $F_{j-1}$ |

---

## 7. Autres modèles de combinaison

### 7.1 Mélange d’experts

Un **mélange d’experts** réunit des modèles spécialisés. Une fonction de routage, aussi appelée *gating*, choisit l’importance de chaque expert **pour l’entrée courante** :

```math
\bar h(x)
=
\sum_{j=1}^{L}w_j(x)h_j(x)
```

**Différence avec un vote pondéré fixe :** ici, $w_j(x)$ dépend de $x$. Un expert peut recevoir beaucoup de poids pour certains exemples et peu pour d’autres.

La spécialisation peut réduire le fait que les modèles fassent les mêmes erreurs. Cependant, une fonction de routage très complexe peut aussi surapprendre.

![Experts et fonction de routage — diapositive 31](assets/semaine-11/31.png)

### 7.2 Classifieurs en cascade

Une **cascade** consulte des modèles l’un après l’autre.

- Si le modèle actuel est **assez confiant**, il produit la décision finale.
- Sinon, l’entrée passe au modèle suivant.
- Les premiers modèles peuvent être simples et peu coûteux.
- Les derniers modèles traitent les cas difficiles et peuvent être plus coûteux.

Avec un seuil de confiance $\theta_j$, on accepte la prédiction de l’étage $j$ si sa confiance $w_j(x)$ atteint ce seuil, après le rejet par les étages précédents.

**Entraînement :** le modèle $h_{j+1}$ utilise les exemples rejetés par $h_j$.

**But principal :** éviter d’exécuter le modèle le plus coûteux sur chaque exemple.

![Passage entre les étages d’une cascade — diapositive 33](assets/semaine-11/33.png)

### 7.3 Surproduction et sélection

On peut d’abord créer **beaucoup de classifieurs candidats**, puis n’en garder qu’un sous-ensemble.

Chaque prédiction $h_j(x)$ peut être vue comme une **caractéristique** donnée à un métaclassifieur. Le choix des modèles à conserver ressemble donc à une sélection de caractéristiques.

Le cours mentionne :

- La sélection séquentielle vers l’avant.
- La sélection séquentielle vers l’arrière.
- Les algorithmes évolutionnaires multiobjectifs.

**But :** conserver des modèles utiles et diversifiés, sans garder tous les candidats.

---

## 8. Repères scikit-learn

| Outil du cours | Rôle |
|---|---|
| `ensemble.BaggingClassifier` | Combine des classifieurs entraînés sur des échantillons différents |
| `ensemble.RandomForestClassifier` | Entraîne une forêt aléatoire de classification |
| `ensemble.AdaBoostClassifier` | Entraîne un ensemble de type AdaBoost |
| `ensemble.GradientBoostingClassifier` | Entraîne un gradient boosting pour la classification |
| `ensemble.HistGradientBoostingClassifier` | Utilise une version du gradient boosting fondée sur la discrétisation |
| `ensemble.VotingClassifier` | Combine des modèles par vote ou par probabilités |
| `multiclass.OutputCodeClassifier` | Utilise des codes de sortie pour la classification multiclasse |

**À distinguer :** ces noms désignent des **classes logicielles**. Les comprendre ne remplace pas l’explication des principes mathématiques qui précèdent.

---

## 9. Tableau de synthèse

| Méthode | Source principale de diversité | Combinaison finale | Idée à retenir |
|---|---|---|---|
| Vote | Modèles différents | Majorité ou poids | Combiner les réponses |
| Codes à correction d’erreurs | Plusieurs problèmes binaires | Code le plus compatible | Résister à certaines erreurs |
| Bagging | Observations tirées avec remise | Vote ou moyenne | Réduire la variance |
| Random subspaces | Variables différentes | Vote ou moyenne | Réduire les erreurs communes |
| Forêt aléatoire | Observations et variables | Vote ou moyenne d’arbres | Stabiliser des arbres |
| AdaBoost | Poids accrus des exemples difficiles | Vote pondéré | Corriger les erreurs précédentes |
| Gradient boosting | Pseudo-résidus | Somme de corrections | Réduire une perte étape par étape |
| Mélange d’experts | Spécialisation | Poids qui dépendent de $x$ | Router vers les bons experts |
| Cascade | Difficulté de l’exemple | Décision du premier étage confiant | Réserver les modèles coûteux aux cas difficiles |

---

## 10. Questions de révision — réponses courtes

**1. Pourquoi la diversité des classifieurs est-elle importante ?**  
Parce que des modèles qui font toujours les mêmes erreurs gagnent peu à être combinés.

**2. Sous quelle condition le théorème de Condorcet favorise-t-il un grand ensemble ?**  
Chaque votant doit avoir $p>1/2$, avec des votes indépendants et identiquement distribués.

**3. Que devient la variance d’une moyenne de $L$ sorties indépendantes de même variance ?**  
Elle est divisée par $L$.

**4. Que se passe-t-il si les sorties des modèles sont fortement corrélées positivement ?**  
La réduction de variance obtenue par la moyenne diminue.

**5. Quelle est la différence entre vote simple et mélange d’experts ?**  
Le vote simple donne le même poids à chaque modèle. Un mélange d’experts peut modifier les poids selon l’entrée $x$.

**6. Que représentent les lignes et les colonnes d’une matrice de codes ?**  
Les lignes représentent les classes; les colonnes représentent les classifieurs binaires.

**7. Si la distance minimale de Hamming est $d=5$, combien d’erreurs peut-on corriger ?**  
Jusqu’à deux erreurs avec un décodage par le code le plus proche.

**8. Quelle est la différence entre bagging et random subspaces ?**  
Le bagging échantillonne les observations; les random subspaces échantillonnent les variables.

**9. Pourquoi les arbres sont-ils adaptés à une forêt aléatoire ?**  
Un arbre seul peut avoir une variance élevée. Combiner des arbres diversifiés peut réduire cette variance.

**10. Dans AdaBoost, que devient un exemple mal classé ?**  
Son importance relative augmente pour l’itération suivante.

**11. Qu’est-ce qu’une souche de décision ?**  
Un classifieur simple qui prend sa décision à partir d’un seul seuil sur une seule variable.

**12. Avec l’erreur quadratique, que prédit le nouveau modèle en gradient boosting ?**  
Les résidus entre les valeurs cibles et les prédictions actuelles.

**13. Qu’est-ce qu’un pseudo-résidu ?**  
Le gradient négatif de la perte par rapport à la prédiction actuelle.

**14. Pourquoi utiliser une cascade ?**  
Pour traiter les cas simples avec des modèles peu coûteux et réserver les modèles plus coûteux aux cas incertains.
