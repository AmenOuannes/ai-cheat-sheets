# Semaine 12 — Prétraitement et analyse de données

**À retenir :** préparer les données, réduire le nombre de variables et choisir une représentation adaptée au problème. Le cours présente ensuite l’ACP, le blanchiment et des méthodes de réduction non linéaire.

## 1. Prétraitement des données

Les algorithmes apprennent à partir des valeurs qu’ils reçoivent. Des variables mal préparées peuvent fausser les résultats :

- Une variable dont les valeurs sont grandes peut dominer une distance euclidienne ou une mesure de similarité.
- Des valeurs élevées peuvent saturer des neurones à activation sigmoïde.
- Des valeurs peuvent manquer à cause d’un capteur, d’une erreur de collecte ou d’une nouvelle mesure.
- Un grand nombre de variables augmente les coûts de calcul et peut inclure des mesures redondantes.

### Ajustement d’échelle *min-max*

On transforme chaque variable $i$ séparément :

```math
x_i'=\frac{x_i-x_i^{\min}}{x_i^{\max}-x_i^{\min}}.
```

Les valeurs utilisées pour calculer le minimum et le maximum se trouvent alors dans $[0,1]$. **Une nouvelle valeur peut sortir de cet intervalle** si elle dépasse les limites observées pendant l’entraînement.

### Standardisation

On soustrait la moyenne $\mu_i$, puis on divise par l’écart-type $\sigma_i$ :

```math
x_i'=\frac{x_i-\mu_i}{\sigma_i}.
```

Chaque variable transformée a une moyenne de zéro et un écart-type de un sur les données utilisées pour calculer ces paramètres. **Cela ne rend pas nécessairement sa distribution normale** et ne supprime pas les corrélations entre variables. La standardisation est moins sensible aux valeurs aberrantes que l’ajustement min-max, mais elle reste sensible à ces valeurs.

**Règle pratique :** calcule les paramètres de transformation sur les données d’entraînement seulement. Applique ensuite les mêmes paramètres aux données de validation, de test et aux nouvelles données.

### Valeurs manquantes : imputation

| Méthode | Avantage | Limite |
|---|---|---|
| Supprimer les observations incomplètes | Simple | Perte de données et biais possible |
| Signaler les valeurs manquantes | Préserve une information sur l’absence | Exige un modèle compatible ou une autre imputation |
| Remplacer par une constante | Simple | La constante peut être peu plausible |
| Remplacer par une valeur observée | Réutilise une valeur réelle | Ne tient pas toujours compte du contexte |
| Remplacer par la moyenne | Simple et rapide | Réduit la variance mesurée |

Une méthode plus élaborée consiste à **prédire la variable manquante** à partir des autres variables. On entraîne, pour chaque variable concernée, un modèle sur les observations où sa valeur est connue. Cette méthode peut produire des valeurs plus plausibles, mais elle peut aussi réduire la variance.

## 2. Réduction de la dimensionnalité

Le but est de passer de $D$ variables à $K$ variables, avec $K<D$.

- **Sélection de caractéristiques :** conserver $K$ variables originales. On peut alors cesser de mesurer les variables retirées.
- **Extraction de caractéristiques :** créer $K$ nouvelles variables à partir des $D$ variables originales. On compresse l’information, mais il faut encore disposer des mesures d’origine.

### Pourquoi réduire le nombre de dimensions ?

La **malédiction de la dimensionnalité** décrit la croissance rapide de l’espace à couvrir quand on ajoute des dimensions. Si une grille contient 100 positions par dimension, elle contient $100^{10}=10^{20}$ positions en dix dimensions. Les données deviennent donc plus dispersées à densité d’échantillonnage égale.

Réduire la dimension peut aussi diminuer les coûts de mesure, de mémoire et de calcul. Un petit nombre de variables facilite l’explication et la visualisation des résultats.

![Croissance du nombre de positions avec la dimension](assets/semaine-12/8.png)

## 3. Sélection de caractéristiques

On cherche un groupe de variables qui conserve de bonnes performances. Le nombre de groupes possibles est :

```math
\binom{D}{K}.
```

Ce nombre croît vite : tester tous les groupes devient peu réaliste. Le cours présente donc des **heuristiques**, qui cherchent une bonne solution sans garantir la meilleure.

### Comment évaluer un groupe de variables ?

| Approche | Principe | Coût |
|---|---|---|
| **Filtre** | Utiliser une mesure indirecte sans réentraîner le modèle | Faible |
| **Enveloppe** (*wrapper*) | Réentraîner et évaluer un modèle pour chaque groupe candidat | Élevé |
| **Embarquée** | Faire la sélection pendant l’entraînement du modèle | Dépend du modèle |

Pour une approche enveloppe, il faut évaluer les groupes avec des données de validation ou une validation croisée. Une faible erreur sur les seules données d’entraînement ne suffit pas.

### Sélection univariée

On évalue les variables une par une :

- **Variance :** retirer les variables presque constantes. Une grande variance ne prouve toutefois pas qu’une variable aide à prédire la cible.
- **Corrélation entre variables :** limiter la redondance.
- **Information mutuelle avec la cible :** mesurer l’information qu’une variable apporte sur cette cible.

Cette méthode peut manquer un groupe de variables utile **seulement lorsque ses membres sont réunis**.

### Sélection avant et arrière

**Sélection avant :** partir d’un groupe vide, puis ajouter à chaque tour la variable qui améliore le plus le critère. On s’arrête, par exemple, après $K$ variables ou lorsque le gain devient inférieur à un seuil. Le cours donne une complexité d’environ $O(KD)$ évaluations de candidats.

**Sélection arrière :** partir de toutes les variables, puis retirer à chaque tour celle dont le retrait nuit le moins au critère.

Ces deux méthodes prennent des décisions locales. Elles peuvent manquer une bonne combinaison de variables. Le cours mentionne aussi des méthodes hybrides, *branch-and-bound* et des algorithmes évolutionnaires qui cherchent à réduire à la fois l’erreur et le nombre de variables.

## 4. Analyse en composantes principales (ACP)

L’**ACP** est une méthode d’extraction **linéaire et non supervisée**. Elle crée de nouveaux axes à partir des variables originales, sans utiliser les étiquettes de classe.

- La première composante suit la direction de plus grande variance.
- La deuxième suit la direction de plus grande variance parmi celles qui sont orthogonales à la première.
- Les composantes suivantes suivent la même règle.

Si $\mu$ est le vecteur moyen et $W=[w_1,\ldots,w_K]$ contient les $K$ directions retenues, la projection est :

```math
z=W^\top(x-\mu).
```

**Interprétation :** on centre les données, puis on exprime chaque observation selon de nouveaux axes. Avec $K<D$, on ne conserve qu’une partie de ces axes.

![Centrage et changement d’axes par l’ACP](assets/semaine-12/20.png)

### Pourquoi les vecteurs propres donnent-ils les composantes ?

Soit $\Sigma$ la matrice de covariance. La variance des données projetées sur un vecteur unitaire $w$ est :

```math
\operatorname{Var}(w^\top x)=w^\top\Sigma w.
```

On cherche le vecteur $w$ qui maximise cette variance sous la contrainte $w^\top w=1$. Avec un multiplicateur de Lagrange $\alpha$ :

```math
L(w,\alpha)=w^\top\Sigma w-\alpha(w^\top w-1).
```

La condition d’optimalité donne :

```math
\Sigma w=\alpha w.
```

C’est l’équation d’un **vecteur propre**. Sa **valeur propre** $\alpha$ est la variance sur cet axe. On choisit donc les vecteurs propres par ordre décroissant de valeur propre : $\lambda_1\geq\lambda_2\geq\cdots\geq\lambda_D$.

Comme la matrice de covariance est symétrique, on peut choisir des vecteurs propres orthonormaux. Dans cette nouvelle base, les composantes sont décorrélées :

```math
W^\top\Sigma W=\operatorname{diag}(\lambda_1,\ldots,\lambda_K).
```

![Directions principales et variances associées](assets/semaine-12/28.png)

### Choisir le nombre $K$ de composantes

La proportion de variance conservée est :

```math
\mathrm{PdV}(K)=
\frac{\sum_{i=1}^{K}\lambda_i}
{\sum_{i=1}^{D}\lambda_i}.
```

Un **tracé en éboulis** montre les valeurs propres triées. Il aide à voir où l’ajout de composantes apporte peu de variance. On peut aussi choisir le plus petit $K$ qui atteint une proportion de variance visée.

![Valeurs propres et variance cumulée sur MNIST](assets/semaine-12/33.png)

### Reconstruction et limites

On peut reconstruire une approximation d’une observation à partir de ses $K$ composantes :

```math
\hat{x}=Wz+\mu=WW^\top(x-\mu)+\mu.
```

Lorsque $K<D$, $WW^\top$ est une **projection**, et non la matrice identité. L’ACP choisit les $K$ directions qui minimisent la somme des erreurs quadratiques de reconstruction :

```math
\sum_t\|\hat{x}^{\,t}-x^t\|^2.
```

Plus $K$ augmente, plus la reconstruction peut conserver de détails.

![Reconstruction de chiffres avec différents nombres de composantes](assets/semaine-12/35.png)

**Limites de l’ACP :** les valeurs aberrantes influencent fortement la variance; les nouvelles composantes sont souvent difficiles à interpréter; et une direction de grande variance n’est pas nécessairement la plus utile pour prédire une classe.

## 5. Transformation blanchissante

La **standardisation** ajuste les variables une à une. Le **blanchiment** va plus loin : il centre les données, retire leurs covariances et donne une variance unitaire à chaque axe transformé.

Avec la décomposition spectrale $\Sigma=WDW^\top$, où $D$ contient les valeurs propres :

```math
z=\Sigma^{-1/2}(x-\mu)
  =WD^{-1/2}W^\top(x-\mu).
```

Si la matrice de covariance est inversible, alors :

```math
\operatorname{Cov}(z)=I.
```

Chaque valeur propre est mise à l’échelle par $1/\sqrt{\lambda_i}$. **Une valeur propre nulle empêche cette division** : il faut retirer cette direction ou régulariser le calcul.

Le lien avec la distance de Mahalanobis est :

```math
(x-\mu)^\top\Sigma^{-1}(x-\mu)=\|z\|^2.
```

Ainsi, la distance de Mahalanobis au carré dans l’espace d’origine correspond à une distance euclidienne au carré dans l’espace blanchi. **Le blanchiment ne rend pas, à lui seul, les données normales**; si les données d’origine suivent une loi normale multivariée, les données blanchies suivent alors une loi normale de moyenne nulle et de covariance identité.

![L’ACP décorrèle les axes; le blanchiment ajuste aussi leur variance](assets/semaine-12/45.png)

## 6. Apprentissage de variété

Une **variété** est une structure de faible dimension qui peut être courbée dans un espace de plus grande dimension. Dans ce cas, une projection linéaire comme l’ACP ne décrit pas toujours bien la structure des données. Le « roulé suisse » illustre cette idée : on veut retrouver une représentation plane qui respecte sa structure.

![Exemple du roulé suisse et de sa représentation déroulée](assets/semaine-12/47.png)

### Positionnement multidimensionnel (MDS)

Le **MDS** place les observations dans moins de dimensions en conservant autant que possible les distances entre les paires. Le cours donne l’exemple de villes placées à partir de leurs distances routières.

La méthode de **Sammon** pénalise l’écart entre les distances d’origine et celles de la représentation réduite. Elle donne aussi plus de poids relatif aux petites distances dans la fonction présentée.

### t-SNE

Le **t-SNE** cherche surtout à préserver les **voisinages locaux** pour visualiser les données en deux ou trois dimensions :

1. Il convertit les proximités entre points d’origine en probabilités de voisinage.
2. Il définit des probabilités de voisinage dans l’espace réduit avec une loi de Student.
3. Il ajuste les positions des points pour réduire la divergence entre les deux ensembles de probabilités.

**Attention :** deux groupes séparés sur une image t-SNE ne prouvent pas que leur distance globale d’origine est préservée. La méthode sert d’abord à explorer les voisinages, pas à mesurer fidèlement toutes les distances.

![Comparaison visuelle de projections MDS et t-SNE](assets/semaine-12/52.png)
