# Semaine 6 — SVM et méthodes à noyau : formules à comprendre

Le perceptron peut échouer à converger si les données ne sont pas séparables. Les moindres carrés pénalisent aussi les points éloignés de la frontière. Le **SVM** cherche un séparateur avec une grande marge.

Entrée : $x\in\mathbb R^D$  
Étiquette : $r^t\in\{-1,+1\}$  
Vecteur de poids : $w$  
Biais : $w_0$  
Score : $h(x)=w^\top x+w_0$

## Marge stricte

La distance signée d’un point à l’hyperplan $h(x)=0$ est $r^t h(x^t)/\|w\|$. Pour que chaque point soit bien classé et à une distance minimale $\rho$ :

Marge géométrique : $\rho$  
Distance à l’hyperplan : $|h(x)|/\|w\|$

$$
\qquad \frac{r^t(w^\top x^t+w_0)}{\|w\|}\geq\rho,\qquad\forall t
$$

La frontière ne change pas si on multiplie $w$ et $w_0$ par le même facteur positif. On fixe cette échelle par la contrainte canonique $\rho\|w\|=1$.

$$
\qquad r^t(w^\top x^t+w_0)\geq1,\qquad\forall t
$$

Les hyperplans de support sont $h(x)=1$ et $h(x)=-1$. La largeur totale de la marge est $2/\|w\|$; maximiser cette marge revient à minimiser la norme des poids.

Objectif SVM strict : $\tfrac12\|w\|^2$  
Contrainte de classement : $r^t(w^\top x^t+w_0)\geq1$

$$
\qquad \min_{w,w_0}\frac12\|w\|^2
\quad\text{sous}\quad r^t(w^\top x^t+w_0)\geq1,\ \forall t
$$

La marge stricte exige que les données soient linéairement séparables dans l’espace utilisé.

## Lagrangien et formulation duale

Pour une contrainte $g_t(w,w_0)\geq0$, on ajoute un multiplicateur $\alpha^t\geq0$. Les conditions KKT incluent la faisabilité et la complémentarité.

Contrainte : $g_t=r^t(w^\top x^t+w_0)-1$  
Multiplicateur : $\alpha^t\geq0$

$$
\qquad L_p=\frac12\|w\|^2
-\sum_{t=1}^{N}\alpha^t\left[r^t(w^\top x^t+w_0)-1\right]
$$

La stationnarité selon $w$ et $w_0$ donne la représentation de $w$ et la contrainte d’équilibre des multiplicateurs :

$$
\qquad w=\sum_{t=1}^{N}\alpha^t r^t x^t,\qquad
\sum_{t=1}^{N}\alpha^t r^t=0
$$

Les conditions KKT réunissent la faisabilité primale, la faisabilité duale, la stationnarité et la complémentarité. La complémentarité précise quand une donnée contribue au séparateur :

$$
\qquad \alpha^t\geq0,\qquad
g_t\geq0,\qquad
\alpha^t g_t=0
$$

Si $\alpha^t>0$, alors $g_t=0$ : la donnée est sur la marge. Ces données sont les **vecteurs de support**. Si une donnée est au-delà de la marge ($g_t>0$), son multiplicateur vaut zéro.

En substituant $w$ dans le Lagrangien, on obtient le problème dual. Il utilise les données seulement via leurs produits scalaires.

$$
\qquad \max_{\alpha}\left[
\sum_{t=1}^{N}\alpha^t
-\frac12\sum_{t=1}^{N}\sum_{s=1}^{N}
\alpha^t\alpha^s r^t r^s(x^t)^\top x^s
\right]
$$

$$
\qquad \text{sous}\quad \alpha^t\geq0,\qquad
\sum_{t=1}^{N}\alpha^t r^t=0
$$

La taille de la formulation duale dépend du nombre d’observations $N$. Le coût de résolution dépend de l’algorithme, de la précision demandée et de la structure des données; $O(N^3)$ ne s’applique qu’à certains solveurs denses.

## Prédiction et biais

La représentation de $w$ donne un score exprimé avec les produits scalaires et les vecteurs de support seulement.

Ensemble des indices de support : $M$  
Score pour une nouvelle entrée : $h(x)$

$$
\qquad h(x)=\sum_{t\in M}\alpha^t r^t(x^t)^\top x+w_0
$$

Pour tout vecteur de support d’un SVM strict, $r^t h(x^t)=1$. On peut calculer le biais pour un support puis moyenner sur les supports pour réduire l’effet des erreurs numériques.

$$
\qquad w_0=\frac{1}{|M|}\sum_{t\in M}
\left[r^t-\sum_{s\in M}\alpha^s r^s(x^s)^\top x^t\right]
$$

## Marges douces

Quand les données ne sont pas séparables, on ajoute une variable d’écart $\xi^t\geq0$ à chaque donnée.

Variable d’écart : $\xi^t$
Paramètre de compromis : $C>0$

$$
\qquad r^t(w^\top x^t+w_0)\geq1-\xi^t,\qquad \xi^t\geq0
$$

$\xi^t=0$ signifie que la marge est respectée. $0<\xi^t<1$ signifie que le point est bien classé mais dans la marge. $\xi^t=1$ place le point sur la frontière; $\xi^t>1$ le classe du mauvais côté. L’objectif minimise la complexité et la somme des violations :

$$
\qquad \min_{w,w_0,\xi}\frac12\|w\|^2+C\sum_{t=1}^{N}\xi^t
$$

Un grand $C$ pénalise fortement les violations; un petit $C$ les tolère davantage. Le dual garde le même objectif que pour la marge stricte, mais chaque multiplicateur a aussi une borne supérieure. Avec un noyau, on remplace chaque produit $(x^t)^\top x^s$ par $K(x^t,x^s)$.

$$
\qquad \max_{\alpha}\left[
\sum_{t=1}^{N}\alpha^t
-\frac12\sum_{t=1}^{N}\sum_{s=1}^{N}
\alpha^t\alpha^s r^t r^s(x^t)^\top x^s
\right]
$$

$$
\qquad \text{sous}\quad
\sum_{t=1}^{N}\alpha^t r^t=0,\qquad
0\leq\alpha^t\leq C
$$

## Fonctions de base et noyaux

Pour une frontière non linéaire, on transforme les entrées par $\phi$ et on sépare linéairement dans l’espace transformé. Cet espace peut avoir une dimension très grande ou infinie.

Transformation : $\phi(x)$  
Noyau : $K(x,y)$  
Produit scalaire transformé : $\phi(x)^\top\phi(y)$

$$
\qquad K(x,y)=\phi(x)^\top\phi(y)
$$

Le **truc du noyau** calcule le produit scalaire transformé directement, sans construire $\phi(x)$. Le score SVM devient :

$$
\qquad h(x)=\sum_{t\in M}\alpha^t r^tK(x^t,x)+w_0
$$

Un noyau doit être symétrique et positif semi-défini pour garantir une optimisation SVM convexe. L’espace induit par le noyau peut être de dimension infinie, même si on le note $\mathcal H$ plutôt que $\mathbb R^K$. Les noyaux usuels comprennent le noyau linéaire, polynomial et gaussien.

Noyau linéaire : $K(x,y)$  
Degré polynomial : entier $q\geq1$  
Largeur gaussienne : $\sigma>0$

$$
\qquad K_{\text{lin}}(x,y)=x^\top y,\qquad
K_{\text{poly}}(x,y)=(x^\top y+1)^q,\qquad
K_{\text{RBF}}(x,y)=\exp\!\left(-\frac{\|x-y\|^2}{\sigma^2}\right)
$$

Avec cette convention, un petit $\sigma$ donne une influence locale et une frontière plus flexible. Un grand $\sigma$ donne une influence plus large et une frontière plus lisse. Il faut choisir $C$ et $\sigma$ avec validation croisée, sans utiliser le jeu de test pour le réglage.

### Preuve : noyau polynomial d’ordre 2 en 2D

Développer le polynôme donne des termes qui peuvent être regroupés comme un produit scalaire de vecteurs transformés. Les facteurs $\sqrt2$ reproduisent les coefficients des termes croisés.

$$
\qquad (x^\top y+1)^2=(x_1y_1+x_2y_2+1)^2
$$

$$
\qquad =1+2x_1y_1+2x_2y_2+2x_1x_2y_1y_2
+x_1^2y_1^2+x_2^2y_2^2
$$

$$
\qquad \phi(x)=
[1,\sqrt2x_1,\sqrt2x_2,\sqrt2x_1x_2,x_1^2,x_2^2]^\top
$$

Le développement de $\phi(x)^\top\phi(y)$ redonne les six termes de $K(x,y)$, y compris les termes croisés de coefficient $2$.

Alors $K(x,y)=\phi(x)^\top\phi(y)$. On calcule ainsi un noyau en dimension d’entrée 2 au lieu d’un produit scalaire explicite en dimension 6.

## SVM et perte hinge

La perte hinge mesure les violations de marge pour un score $y^t=h(x^t)$.

Score : $y^t=h(x^t)$  
Perte hinge : $L_{\text{hinge}}$

$$
\qquad L_{\text{hinge}}(y^t,r^t)=\max(1-y^tr^t,0)
$$

La perte est nulle si $r^th(x^t)\geq1$. Elle est positive si le point est dans la marge ou mal classé. La formulation hinge équivalente minimise :

$$
\qquad \frac12\|w\|^2+C\sum_{t=1}^{N}
\max\!\left(1-r^t(w^\top x^t+w_0),0\right)
$$

On optimise les poids et le biais; on n’optimise pas les multiplicateurs $\alpha^t$ par une simple descente du gradient. En dual, ceux-ci doivent respecter les contraintes d’équilibre et de borne ci-dessus.

## Distance induite et matrice de Gram

La distance euclidienne dans l’espace transformé peut s’exprimer avec le noyau uniquement. On développe le carré de la norme et on remplace les produits scalaires par $K$.

$$
\qquad d_{\phi}(x,y)^2=\|\phi(x)-\phi(y)\|^2
=K(x,x)+K(y,y)-2K(x,y)
$$

En effet, $\|a-b\|^2=a^\top a+b^\top b-2a^\top b$. En posant $a=\phi(x)$ et $b=\phi(y)$, on obtient la formule ci-dessus.

La matrice de Gram rassemble les noyaux de chaque paire d’observations. Elle est symétrique et positive semi-définie lorsque $K$ est un noyau valide. La positivité découle du fait qu’un produit quadratique de la matrice est une norme au carré.

Entrée de matrice de Gram : $G_{ts}$  
Observation $t$ : $x^t$  
Observation $s$ : $x^s$

$$
\qquad G_{ts}=K(x^t,x^s)
$$

Pour des coefficients quelconques $c_t$, la forme quadratique de Gram vaut :

$$
\qquad \sum_{t=1}^{N}\sum_{s=1}^{N}c_tc_sG_{ts}
=\left\|\sum_{t=1}^{N}c_t\phi(x^t)\right\|^2\geq0
$$

La matrice de Gram suffit à exprimer le problème dual du SVM et permet aussi de calculer des distances dans l’espace induit par le noyau.
