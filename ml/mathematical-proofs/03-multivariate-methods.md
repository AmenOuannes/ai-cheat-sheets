# Semaine 3 — Méthodes multivariées : formules à comprendre

Une donnée **multivariée** contient plusieurs caractéristiques. On représente chaque observation par un vecteur et l’ensemble des observations par une matrice.

Nombre d’observations : $N$  
Nombre de caractéristiques : $D$  
Observation numéro : $x^t$  
Caractéristique $i$ de l’observation $t$ : $x_i^t$  
Matrice des observations : $X\in\mathbb R^{N\times D}$

$$
\qquad x^t=[x_1^t,\ldots,x_D^t]^\top
$$

Chaque ligne de $X$ représente une observation. Chaque colonne représente une caractéristique.

## Moyenne, covariance et corrélation

La moyenne vectorielle contient la moyenne de chaque caractéristique. La covariance décrit les variations de chaque caractéristique et les variations conjointes entre deux caractéristiques.

Moyenne de la caractéristique $i$ : $\mu_i$  
Vecteur moyen : $\mu$  
Variance de la caractéristique $i$ : $\sigma_i^2$  
Covariance entre $i$ et $j$ : $\sigma_{i,j}$  
Matrice de covariance : $\Sigma$

$$
\qquad \mu=\mathbb E[X],\qquad
\Sigma=\operatorname{Cov}(X)
=\mathbb E[(X-\mu)(X-\mu)^\top]
=\mathbb E[XX^\top]-\mu\mu^\top
$$

La matrice $\Sigma$ est symétrique. Ses valeurs diagonales sont les variances. Si deux caractéristiques sont indépendantes, leur covariance est nulle; l’inverse n’est pas toujours vrai.

Corrélation entre $i$ et $j$ : $\rho_{i,j}$

$$
\qquad \rho_{i,j}=\frac{\sigma_{i,j}}{\sigma_i\sigma_j},\qquad
-1\leq\rho_{i,j}\leq1
$$

Pour estimer les paramètres avec $N$ observations, le maximum de vraisemblance utilise un diviseur $N$.

Moyenne estimée : $m$  
Covariance estimée : $S$  
Moyenne estimée de la caractéristique $i$ : $m_i$  
Covariance estimée entre $i$ et $j$ : $s_{i,j}$

$$
\qquad m=\frac{1}{N}\sum_{t=1}^{N}x^t,\qquad
S=\frac{1}{N}\sum_{t=1}^{N}(x^t-m)(x^t-m)^\top
$$

### Propriété positive de la covariance

Pour tout vecteur $v$, la forme quadratique $v^\top\Sigma v$ est une variance, donc elle est positive ou nulle. La matrice $S$ décrit la dispersion observée autour de $m$.

$$
\qquad v^\top\Sigma v=\operatorname{Var}(v^\top X)\geq0
$$

## Loi normale multivariée

La loi normale multivariée étend la loi normale à $D$ dimensions. $\mu$ fixe le centre; $\Sigma$ fixe la forme et l’orientation.

Dimension : $D$  
Densité : $p(x)$  
Vecteur moyen : $\mu$  
Matrice de covariance : $\Sigma$

$$
\qquad p(x)=\frac{1}{(2\pi)^{D/2}|\Sigma|^{1/2}}
\exp\!\left(-\frac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\right)
$$

Déterminant $|\Sigma|$ : facteur de normalisation lié au volume de la distribution.  
Inverse $\Sigma^{-1}$ : pondération des écarts selon les variances et corrélations.

La distance de Mahalanobis mesure l’écart à la moyenne en tenant compte de la covariance.

Distance de Mahalanobis au carré : $D_M(x)$

$$
\qquad D_M(x)=(x-\mu)^\top\Sigma^{-1}(x-\mu)
$$

Les points à distance de Mahalanobis constante forment les courbes de niveau de la densité. Si $x$ suit une loi normale multivariée, une projection linéaire $W^\top x$ suit aussi une loi normale, de moyenne $W^\top\mu$ et de covariance $W^\top\Sigma W$.

## Classement gaussien

Pour chaque classe, on modélise les données par une loi normale. Le classifieur choisit la classe dont le score discriminant est le plus grand.

Classe : $C_i$  
Probabilité a priori : $P(C_i)$  
Moyenne de la classe : $\mu_i$  
Covariance de la classe : $\Sigma_i$  
Score discriminant : $h_i(x)$

$$
\qquad h_i(x)=\log p(x\mid C_i)+\log P(C_i)
$$

Avec une loi normale, le score devient :

$$
\qquad h_i(x)=-\frac12\log|\Sigma_i|
-\frac12(x-\mu_i)^\top\Sigma_i^{-1}(x-\mu_i)
+\log P(C_i)
$$

Dans l’estimation, $r_i^t=1$ si l’observation $t$ appartient à $C_i$, et $0$ sinon. $N_i=\sum_t r_i^t$ est le nombre d’observations de la classe.

Indicateur de classe : $r_i^t$  
Nombre d’observations dans la classe : $N_i$  
Prior estimé : $\hat P(C_i)$  
Moyenne estimée : $m_i$  
Covariance estimée : $S_i$

$$
\qquad \hat P(C_i)=\frac{N_i}{N},\qquad
m_i=\frac{1}{N_i}\sum_{t=1}^{N}r_i^t x^t,\qquad
S_i=\frac{1}{N_i}\sum_{t=1}^{N}r_i^t(x^t-m_i)(x^t-m_i)^\top
$$

### QDA et LDA

**QDA** utilise une covariance différente pour chaque classe. Son score est quadratique en $x$.

**LDA** partage la même covariance $S$ entre les classes. En développant le score, le terme $x^\top S^{-1}x$ est identique pour chaque classe; il ne change donc pas le classement et peut être supprimé.

Covariance partagée : $S$  
Poids de la classe : $w_i$  
Biais de la classe : $w_{i0}$

$$
\qquad h_i(x)=w_i^\top x+w_{i0},\qquad
w_i=S^{-1}m_i,\qquad
w_{i0}=-\frac12m_i^\top S^{-1}m_i+\log\hat P(C_i)
$$

Dans la variante simplifiée du cours, **Bayes naïf** suppose des caractéristiques indépendantes et une covariance diagonale partagée entre les classes. Il faut estimer $D$ variances au lieu d’une matrice complète. Comme ces variances sont communes, le terme de normalisation est le même pour toutes les classes et peut être supprimé du score.

Variance partagée de la caractéristique $j$ : $s_j^2$  
Moyenne de la caractéristique $j$ dans $C_i$ : $m_{i,j}$

$$
\qquad h_i(x)=-\frac12\sum_{j=1}^{D}
\left(\frac{x_j-m_{i,j}}{s_j}\right)^2+\log\hat P(C_i)
$$

Si les covariances sont isotropes et les probabilités a priori égales, choisir la meilleure classe revient à choisir la moyenne la plus proche :

$$
\qquad \hat C(x)=\arg\min_i\|x-m_i\|^2
$$

## Dimensionnalité et régularisation

Une covariance complète a $D(D+1)/2$ paramètres indépendants. Avec $K$ classes, QDA demande donc beaucoup de paramètres. Si $D$ est grand et $N$ petit, les covariances estimées peuvent être instables ou singulières.

Nombre de classes : $K$  
Paramètres des moyennes : $KD$  
Paramètres d’une covariance partagée : $D(D+1)/2$  
Paramètres des covariances de QDA : $KD(D+1)/2$

Une régularisation peut mélanger une covariance isotrope, une covariance partagée et une covariance propre à la classe.

Covariance régularisée de la classe $i$ : $\Sigma_i'$  
Poids de régularisation : $\alpha$ et $\beta$  
Matrice identité : $I$

$$
\qquad \Sigma_i'=\alpha\sigma^2 I+\beta\Sigma+(1-\alpha-\beta)\Sigma_i
$$

## Densités mélange

Une classe peut contenir plusieurs groupes. Une densité mélange représente la densité comme une somme pondérée de densités de groupes.

Groupe : $G_i$  
Probabilité du groupe : $P(G_i)$  
Densité du groupe : $p(x\mid G_i)$

$$
\qquad p(x)=\sum_{i=1}^{K}p(x\mid G_i)P(G_i),\qquad
\sum_{i=1}^{K}P(G_i)=1
$$

La probabilité qu’une observation appartienne à un groupe se calcule avec Bayes :

$$
\qquad P(G_i\mid x)=
\frac{P(G_i)p(x\mid G_i)}
{\sum_{j=1}^{K}P(G_j)p(x\mid G_j)}
$$

## Régression multivariée

La régression prédit une valeur numérique à partir de $D$ caractéristiques. Avec un bruit gaussien de moyenne nulle et de variance constante, maximiser la vraisemblance revient à minimiser la somme des erreurs au carré.

Valeur observée : $r^t$  
Poids et biais : $w_0,w_1,\ldots,w_D$  
Bruit : $\epsilon$  
Erreur quadratique : $E(w)$

$$
\qquad r^t=w_0+\sum_{j=1}^{D}w_jx_j^t+\epsilon
$$

### Preuve des équations normales

On ajoute une colonne de $1$ à la matrice des données pour inclure le biais. La prédiction devient $Xw$. On dérive l’erreur quadratique par rapport à $w$ et on pose le gradient à zéro.

Matrice de conception avec colonne de $1$ : $X$  
Vecteur des poids : $w$  
Vecteur des réponses : $r$  
Résidu : $r-Xw$

$$
\qquad E(w)=\frac12\|r-Xw\|^2
$$

$$
\qquad \nabla_w E=X^\top(Xw-r)=0
\qquad\Longrightarrow\qquad X^\top Xw=X^\top r
$$

Si $X^\top X$ est inversible, la solution est :

$$
\qquad w=(X^\top X)^{-1}X^\top r
$$

Cette formule exige que les colonnes de $X$ soient indépendantes. Sinon, il faut utiliser une méthode qui traite la singularité, comme la pseudo-inverse ou la régularisation.
