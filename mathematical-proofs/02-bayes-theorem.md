# Bayes, estimation et régression : formules à comprendre

On observe $N$ données. Une méthode **paramétrique** suppose que ces données suivent une loi définie par des paramètres inconnus.

Nombre de données : $N$  
Donnée numéro : $x^t$  
Indice de donnée : $t$  
Loi des données : $p(x\mid\theta)$  
Paramètres inconnus : $\theta$  
Moyenne d’une loi normale : $\mu$  
Écart-type d’une loi normale : $\sigma$

Si les données sont indépendantes et suivent la même loi, leur **vraisemblance** est un produit. Son logarithme transforme le produit en somme :

Vraisemblance : $\ell(\theta)$  
Log-vraisemblance : $\log\ell(\theta)$

$$
\qquad \ell(\theta)=\prod_{t=1}^{N}p(x^t\mid\theta),\qquad
\log\ell(\theta)=\sum_{t=1}^{N}\log p(x^t\mid\theta)
$$

$\ell(\theta)$ mesure à quel point les paramètres rendent les données observées plausibles. **Maximum de vraisemblance** signifie choisir les paramètres qui maximisent cette valeur. Le logarithme conserve l’ordre des valeurs et ne change donc pas ce choix.

Pour une variable de Bernoulli, chaque donnée vaut $1$ ou $0$. Le paramètre $p$ est la probabilité d’obtenir $1$.

Valeur observée : $x^t\in\{0,1\}$  
Nombre de valeurs égales à $1$ : $S=\sum_t x^t$  
Probabilité estimée d’obtenir $1$ : $\hat p$

$$
\qquad \log\ell(p)=S\log p+(N-S)\log(1-p)
\qquad\Longrightarrow\qquad
\hat p=\frac{S}{N}
$$

Pour obtenir $\hat p$, on dérive la log-vraisemblance par rapport à $p$, puis on met la dérivée à zéro. La meilleure estimation de $p$ est la proportion de $1$ observés.

Pour une loi normale, les estimations par maximum de vraisemblance sont :

Moyenne estimée : $m$  
Variance estimée : $s^2$  
Écart-type estimé : $s$  
Vraie moyenne : $\mu$  
Vraie variance : $\sigma^2$

$$
\qquad m=\frac{1}{N}\sum_{t=1}^{N}x^t,\qquad
s^2=\frac{1}{N}\sum_{t=1}^{N}(x^t-m)^2
$$

$m$ estime $\mu$. La moyenne est **sans biais** : sur tous les échantillons possibles, sa valeur moyenne est $\mu$. Sa variance vaut $\sigma^2/N$; elle devient moins variable quand $N$ augmente.

L’estimation $s^2$ est **biaisée** :

Espérance de la variance estimée : $\mathbb E[s^2]$  
Facteur de biais : $\frac{N-1}{N}$

$$
\qquad \mathbb E[s^2]=\frac{N-1}{N}\sigma^2
$$

$s^2$ sous-estime donc la variance en moyenne. Pour obtenir une estimation sans biais de $\sigma^2$, on divise la somme des carrés par $N-1$ plutôt que par $N$. C’est un objectif différent du maximum de vraisemblance.

La **formule de Bayes** révise la probabilité d’une classe après l’observation de $x$.

Classe évaluée : $C_i$  
Indice de classe : $i$ ou $k$  
Nombre de classes : $K$  
Probabilité avant observation : $P(C_i)$  
Vraisemblance dans la classe : $p(x\mid C_i)$  
Probabilité après observation : $P(C_i\mid x)$

$$
\qquad P(C_i\mid x)=
\frac{p(x\mid C_i)P(C_i)}
{\sum_{k=1}^{K}p(x\mid C_k)P(C_k)}
$$

Le dénominateur garantit que les probabilités après observation totalisent $1$. La probabilité $P(C_i\mid x)$ est la probabilité de la classe après avoir vu $x$.

### Preuve de la formule de Bayes

On part de la définition de la probabilité conditionnelle et de la règle des probabilités totales :

Probabilité conjointe : $p(x,C_i)$  
Probabilité de l’observation : $p(x)$  
Probabilité a priori de la classe : $P(C_i)$  
Vraisemblance : $p(x\mid C_i)$

$$
\qquad P(C_i\mid x)=\frac{p(x,C_i)}{p(x)},\qquad
p(x,C_i)=p(x\mid C_i)P(C_i)
$$

Les classes $C_1,\ldots,C_K$ couvrent tous les cas possibles. Donc, par la règle des probabilités totales :

$$
\qquad p(x)=\sum_{k=1}^{K}p(x\mid C_k)P(C_k)
$$

En remplaçant $p(x,C_i)$ et $p(x)$ dans la définition conditionnelle, on obtient :

$$
\qquad P(C_i\mid x)=
\frac{p(x\mid C_i)P(C_i)}
{\sum_{k=1}^{K}p(x\mid C_k)P(C_k)}
$$

Choisir la classe la plus probable convient seulement si toutes les erreurs ont le même coût. Sinon, on calcule le **risque** de chaque action.

Action : $\alpha_i$  
Classe réelle : $C_k$  
Coût de l’action : $L(\alpha_i,C_k)$  
Risque après observation : $R(\alpha_i\mid x)$

$$
\qquad R(\alpha_i\mid x)=\sum_{k=1}^{K}L(\alpha_i,C_k)P(C_k\mid x)
$$

$\alpha_i$ signifie « choisir la classe $i$ ». $L(\alpha_i,C_k)$ est le coût de cette action si la vraie classe est $C_k$. On choisit l’action de plus faible risque.

Avec une perte de $0$ pour une bonne réponse et de $1$ pour une erreur, le risque se simplifie :

Risque de choisir $C_i$ : $R(\alpha_i\mid x)$  
Probabilité d’une autre classe : $P(C_k\mid x)$, pour $k\ne i$

$$
\qquad R(\alpha_i\mid x)
=\sum_{k\ne i}P(C_k\mid x)
=1-P(C_i\mid x)
$$

Minimiser le risque revient donc à choisir la classe la plus probable. Si refuser de répondre coûte $\lambda$, le risque du refus vaut $\lambda$. On refuse lorsque la probabilité de la meilleure classe est inférieure à $1-\lambda$.

En **régression**, on prédit une valeur à partir d’une entrée. Si les erreurs suivent une loi normale de moyenne $0$ et de variance constante $\sigma^2$, la log-vraisemblance est :

Entrée : $x^t$  
Valeur à prédire : $r^t$  
Prédiction : $h(x^t\mid\theta)$  
Variance du bruit : $\sigma^2$  
Log-vraisemblance : $\log\ell(\theta)$

$$
\qquad \log\ell(\theta)
=\text{constante}
-\frac{1}{2\sigma^2}
\sum_{t=1}^{N}\left(r^t-h(x^t\mid\theta)\right)^2
$$

$\sigma^2$ mesure la dispersion du bruit et ne change pas quand on ajuste $\theta$. Maximiser cette log-vraisemblance revient donc à minimiser la somme des erreurs au carré : c’est la méthode des moindres carrés.

L’erreur sur de nouvelles données se décompose en trois éléments :

Erreur attendue : erreur moyenne sur de nouvelles données  
Bruit irréductible : variation des données que le modèle ne peut pas supprimer  
Biais : écart entre la prédiction moyenne et la vraie relation  
Variance : variation des prédictions entre les échantillons d’entraînement

$$
\qquad \text{erreur attendue}
=\text{bruit irréductible}
+\text{biais}^2
+\text{variance du modèle}
$$

Un modèle trop simple a souvent un biais élevé; un modèle trop complexe, une variance élevée. La validation croisée aide à choisir une complexité qui prédit bien sur des données non vues.
