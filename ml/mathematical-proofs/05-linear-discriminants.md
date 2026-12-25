# Discriminants linéaires : formules à comprendre

Un modèle **génératif** estime les densités $p(x\mid C_i)$, puis classe avec Bayes. Un modèle **discriminatif** apprend directement une frontière entre les classes.

Entrée : $x\in\mathbb R^D$  
Coordonnée $j$ : $x_j$  
Vecteur de poids : $w$  
Biais : $w_0$  
Score : $h(x)$

$$
\qquad h(x\mid w,w_0)=w^\top x+w_0=\sum_{j=1}^{D}w_jx_j+w_0
$$

$w$ fixe l’orientation de l’hyperplan; $w_0$ fixe sa position. À deux classes, $x$ est dans $C_1$ si $h(x)\geq0$, et dans $C_2$ sinon. La distance signée à l’hyperplan est $h(x)/\|w\|$.

## Descente du gradient

On minimise un critère d’erreur $E$ en déplaçant les poids dans la direction opposée au gradient.

Poids : $w_j$  
Taux d’apprentissage : $\eta$  
Dérivée de l’erreur : $\partial E/\partial w_j$

$$
\qquad w_j\leftarrow w_j+\Delta w_j,\qquad
\Delta w_j=-\eta\frac{\partial E}{\partial w_j}
$$

Un taux trop petit ralentit l’apprentissage. Un taux trop grand peut le rendre instable. Le choix du critère $E$ distingue les méthodes ci-dessous.

## Perceptron

Les étiquettes sont $-1$ ou $+1$. Une donnée mal classée ou sur la frontière vérifie $r^t h(x^t)\leq0$. Le critère pénalise ces données.

Étiquette : $r^t\in\{-1,+1\}$  
Ensemble des données mal classées ou sur la frontière : $Y=\{x^t:r^th(x^t)\leq0\}$  
Critère du perceptron : $E_{\text{percp}}$

$$
\qquad E_{\text{percp}}=-\sum_{x^t\in Y}r^t h(x^t\mid w,w_0)
$$

Le critère est positif ou nul. Il vaut zéro si toutes les données ont un score correct; une donnée exactement sur la frontière peut aussi contribuer zéro. La dérivée donne la mise à jour suivante :

Coordonnée $j$ de la donnée : $x_j^t$  
Changement du poids : $\Delta w_j$  
Changement du biais : $\Delta w_0$

$$
\qquad \Delta w_j=\eta\sum_{x^t\in Y}r^t x_j^t,\qquad
\Delta w_0=\eta\sum_{x^t\in Y}r^t
$$

Pour une donnée d’étiquette $+1$, la mise à jour pousse le score vers le positif; pour une étiquette $-1$, elle le pousse vers le négatif. Sous les hypothèses standard — ensemble fini, données linéairement séparables et taux d’apprentissage positif fixe — le perceptron converge. Si les données ne sont pas séparables, il peut ne pas converger.

## Moindres carrés

Les moindres carrés traitent les étiquettes et les scores comme des nombres réels. Ils minimisent l’erreur quadratique sur toutes les données.

Ensemble d’entraînement : $X$  
Réponse : $r^t$  
Prédiction : $h(x^t)$  
Erreur d’une donnée : $e(x^t)=r^t-h(x^t)$  
Critère quadratique : $E_{\text{quad}}$

$$
\qquad E_{\text{quad}}=\frac12\sum_{x^t\in X}
\left(r^t-h(x^t\mid w,w_0)\right)^2
$$

Le facteur $1/2$ simplifie la dérivée. Le gradient donne :

$$
\qquad \Delta w_j=\eta\sum_{x^t\in X}e(x^t)x_j^t,\qquad
\Delta w_0=\eta\sum_{x^t\in X}e(x^t)
$$

Le critère a un minimum global; la descente du gradient converge si le taux d’apprentissage est adapté. Les données éloignées de la frontière peuvent avoir une grande erreur quadratique et influencer fortement la solution.

## Lien avec le classement bayésien

Si les classes suivent des lois normales avec une covariance partagée, le score bayésien est linéaire. Le terme quadratique commun à toutes les classes ne change pas leur classement.

Classe : $C_i$  
Moyenne estimée : $m_i$  
Covariance partagée estimée : $S$  
Prior estimé : $\hat P(C_i)$

$$
\qquad h_i(x)=w_i^\top x+w_{i,0},\qquad
w_i=S^{-1}m_i,\qquad
w_{i,0}=-\frac12m_i^\top S^{-1}m_i+\log\hat P(C_i)
$$

Un classifieur bayésien gaussien à covariance partagée est donc un discriminant linéaire.

## Logit, sigmoïde et régression logistique

Pour deux classes, la probabilité de $C_1$ est $y$ et celle de $C_2$ est $1-y$. Pour $0<y<1$, le **logit** transforme cette probabilité en un score réel.

Probabilité de $C_1$ : $y=P(C_1\mid x)$  
Probabilité de $C_2$ : $1-y$  
Logit : $\operatorname{logit}(y)$  
Score linéaire : $a=w^\top x+w_0$

$$
\qquad \operatorname{logit}(y)=\log\frac{y}{1-y}
$$

Avec deux lois normales de covariance partagée, le logit est linéaire. Le biais dépend aussi des moyennes, de la covariance et des probabilités a priori :

Moyennes de classe : $\mu_1,\mu_2$  
Covariance commune : $\Sigma$  
Poids du logit : $w=\Sigma^{-1}(\mu_1-\mu_2)$

$$
\qquad \operatorname{logit}(y)=w^\top x+w_0,\qquad
w_0=-\frac12\left(\mu_1^\top\Sigma^{-1}\mu_1-\mu_2^\top\Sigma^{-1}\mu_2\right)
+\log\frac{P(C_1)}{P(C_2)}
$$

La fonction inverse du logit est la **sigmoïde**. Elle transforme le score réel en probabilité.

$$
\qquad y=\frac{1}{1+\exp(-a)}
=\frac{1}{1+\exp[-(w^\top x+w_0)]}
$$

Si $a=0$, alors $y=0.5$ : c’est la frontière de décision lorsque les deux classes ont le même coût d’erreur.

En régression logistique, $r^t\in\{0,1\}$ et la réponse suit une loi de Bernoulli de paramètre $y^t$. La log-vraisemblance négative est l’entropie croisée.

Étiquette : $r^t\in\{0,1\}$  
Probabilité prédite : $y^t$  
Entropie croisée : $E_{\text{entr}}$

$$
\qquad E_{\text{entr}}=-\sum_t\left[
r^t\log y^t+(1-r^t)\log(1-y^t)\right]
$$

Si $r^t=1$, le coût diminue quand $y^t$ approche $1$. Si $r^t=0$, il diminue quand $y^t$ approche $0$.

### Preuve du gradient logistique

Pour une observation, la dérivée de l’entropie croisée par rapport à $y^t$ est :

$$
\qquad E_t=-r^t\log y^t-(1-r^t)\log(1-y^t)
$$

$$
\qquad \frac{\partial E_t}{\partial y^t}
=-\frac{r^t}{y^t}+\frac{1-r^t}{1-y^t}
=\frac{y^t-r^t}{y^t(1-y^t)}
$$

La dérivée de la sigmoïde par rapport au score $a^t$ est :

$$
\qquad y^t=\frac{1}{1+e^{-a^t}}
\quad\Longrightarrow\quad
\frac{dy^t}{da^t}=y^t(1-y^t)
$$

Comme $a^t=w^\top x^t+w_0$, on a $\partial a^t/\partial w_j=x_j^t$ et $\partial a^t/\partial w_0=1$. La règle de chaîne annule les facteurs $y^t(1-y^t)$ :

$$
\qquad \frac{\partial E_t}{\partial w_j}
=\frac{\partial E_t}{\partial y^t}
\frac{\partial y^t}{\partial a^t}
\frac{\partial a^t}{\partial w_j}
=(y^t-r^t)x_j^t
$$

La mise à jour par descente du gradient utilise donc le résidu $r^t-y^t$ :

$$
\qquad \Delta w_j=\eta\sum_t(r^t-y^t)x_j^t,\qquad
\Delta w_0=\eta\sum_t(r^t-y^t)
$$

La forme ressemble au gradient des moindres carrés, mais la prédiction $y^t$ est une probabilité.

## Régularisation

La régularisation pénalise les grands poids. $\lambda$ règle la force de la pénalité. En général, on ne régularise pas le biais $w_0$.

Pénalité Ridge : norme $\ell_2$  
Pénalité LASSO : norme $\ell_1$  
Paramètre de régularisation : $\lambda\geq0$

$$
\qquad E_{\text{ridge}}=E_{\text{quad}}+\lambda\sum_{j=1}^{D}w_j^2,\qquad
E_{\text{LASSO}}=E_{\text{quad}}+\lambda\sum_{j=1}^{D}|w_j|
$$

Ridge réduit les poids de façon continue. LASSO peut mettre certains poids à zéro et ainsi sélectionner des caractéristiques. Il est non différentiable à zéro; on utilise des méthodes adaptées, comme le sous-gradient. Normaliser les caractéristiques rend la pénalité plus comparable entre les poids.

## Plusieurs classes et méthodes d’apprentissage

**Un contre tous** entraîne $K$ discriminants, puis choisit le score le plus élevé. **Par paires** entraîne un classifieur pour chaque paire de classes. Les règles de vote ou d’agrégation doivent suivre la convention choisie pour les scores; la somme des scores n’est pas valide pour toutes les conventions par paires.

Nombre de classes : $K$  
Nombre de classifieurs par paires : $K(K-1)/2$

**Par lots :** un pas après le calcul du gradient sur toutes les données. **En ligne :** un pas après chaque donnée. **Stochastique :** un pas calculé avec un échantillon ou un mini-lot. Un taux décroissant peut aider l’optimisation à se stabiliser, mais $\eta_l=1/l$ n’est pas une règle universelle.

## Fonctions de base

Une transformation non linéaire des entrées peut rendre une séparation linéaire possible dans un espace transformé. Le modèle reste linéaire par rapport aux poids.

Transformation : $\phi(x)$  
Caractéristique transformée $j$ : $\phi_j(x)$  
Dimension transformée : $K$

$$
\qquad h(x)=\sum_{j=1}^{K}w_j\phi_j(x)+w_0
$$

Pour XOR, une transformation utile est :

$$
\qquad \phi(x)=[x_1,x_2,x_1x_2]^\top
$$

Pour $x_1,x_2\in\{0,1\}$ et les étiquettes XOR, $w=[1,1,-2]^\top$ et $w_0=-0.5$ donnent un score positif pour $(0,1)$ et $(1,0)$, et négatif pour $(0,0)$ et $(1,1)$. La séparation devient linéaire dans l’espace transformé.
