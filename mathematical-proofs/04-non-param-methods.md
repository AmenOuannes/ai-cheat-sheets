# Semaine 4 — Méthodes non paramétriques : formules à comprendre

Une méthode **non paramétrique** estime une densité directement avec les données, sans supposer une forme de distribution connue. Les trois méthodes principales sont l’histogramme, l’estimation par noyau et les $k$-plus proches voisins ($k$-PPV).

Nombre de données : $N$  
Donnée numéro : $x^t$  
Point où l’on estime la densité : $x$  
Densité estimée : $\hat p(x)$  
Largeur de fenêtre : $h$  
Nombre de dimensions : $D$

## Principe de l’estimation

La probabilité d’être dans un petit intervalle est environ sa largeur multipliée par la densité. On estime cette probabilité par la proportion de données dans l’intervalle, puis on divise par sa largeur.

Intervalle : $[a,a+h]$  
Nombre de données dans l’intervalle : $\#\{x^t\in[a,a+h]\}$

$$
\qquad \hat p(a)\approx\frac{1}{h}
\frac{\#\{x^t\in[a,a+h]\}}{N}
$$

$\#\{\cdot\}$ compte les éléments de l’ensemble. La division par $N$ donne une proportion; la division par $h$ donne une densité.

## Histogramme et fenêtre de Parzen

L’histogramme découpe l’axe en compartiments de largeur $h$. L’origine $x_0$ fixe leurs frontières.

Origine des compartiments : $x_0$  
Largeur d’un compartiment : $h$  
Nombre de données dans le compartiment de $x$ : $n_x$

$$
\qquad \hat p(x)=\frac{n_x}{Nh}
$$

Une petite largeur crée beaucoup de pics. Une grande largeur donne une estimation plus lisse, mais moins précise. L’origine peut créer des discontinuités aux frontières.

L’estimateur naïf, ou **fenêtre de Parzen**, place une boîte centrée sur $x$ et de largeur $2h$. Il ne dépend donc pas d’une origine $x_0$.

Distance normalisée entre $x$ et $x^t$ : $u=(x-x^t)/h$  
Fonction boîte : $w(u)$

$$
\qquad \hat p(x)=\frac{1}{2Nh}\sum_{t=1}^{N}
w\!\left(\frac{x-x^t}{h}\right),\qquad
w(u)=\begin{cases}1&|u|<1\\0&\text{sinon}\end{cases}
$$

$w(u)=1$ si la donnée est à moins de $h$ de $x$. La somme compte les données dans la boîte.

## Estimation par noyau

L’estimation par noyau remplace la boîte par une fonction $K$. Chaque donnée ajoute une bosse; $K$ règle sa forme et $h$ règle sa largeur.

Noyau : $K(u)$  
Distance normalisée : $u=(x-x^t)/h$  
Noyau gaussien : $K(u)$

$$
\qquad \hat p(x)=\frac{1}{Nh}\sum_{t=1}^{N}
K\!\left(\frac{x-x^t}{h}\right),\qquad
K(u)=\frac{1}{\sqrt{2\pi}}\exp\!\left(-\frac{u^2}{2}\right)
$$

En $D$ dimensions, le volume associé à la fenêtre varie comme $h^D$. Le facteur de normalisation devient donc $1/(Nh^D)$.

$$
\qquad \hat p(x)=\frac{1}{Nh^D}\sum_{t=1}^{N}
K\!\left(\frac{x-x^t}{h}\right)
$$

### Preuve que l’estimateur par noyau est une densité valide

Si $K(u)\geq0$ et $\int K(u)\,du=1$, alors chaque noyau est positif et son intégrale vaut $1$. En posant $u=(x-x^t)/h$, on a $dx=h\,du$.

$$
\qquad \int\hat p(x)\,dx
=\frac{1}{Nh}\sum_{t=1}^{N}\int K\!\left(\frac{x-x^t}{h}\right)dx
=\frac{1}{Nh}\sum_{t=1}^{N}h
=1
$$

Ainsi, $\hat p(x)$ est positive et son aire totale vaut $1$. En $D$ dimensions, le changement de variable apporte le volume $h^D$ et le même raisonnement s’applique.

### Largeur et convergence

Une petite fenêtre suit les détails locaux, mais peut produire une estimation irrégulière. Une grande fenêtre lisse davantage, mais peut masquer la structure des données.

Largeur avec $N$ données : $h_N$  
Largeur de référence : $h_1$

$$
\qquad h_N=\frac{h_1}{\sqrt N}
$$

En une dimension, la convergence demande $h\to0$ et $Nh\to\infty$. En $D$ dimensions, la condition correspondante est $Nh^D\to\infty$. La fenêtre diminue, mais le nombre de données dans la fenêtre augmente.

## Noyau pour le classement

On estime une densité séparée pour chaque classe. $r_i^t=1$ si l’observation $t$ appartient à $C_i$, et $0$ sinon. $N_i$ est le nombre d’observations de cette classe.

Classe : $C_i$  
Indicateur d’appartenance : $r_i^t$  
Nombre de données de la classe : $N_i$  
Prior estimé : $\hat P(C_i)$

$$
\qquad \hat p(x\mid C_i)=\frac{1}{N_i h^D}
\sum_{t=1}^{N}K\!\left(\frac{x-x^t}{h}\right)r_i^t,\qquad
\hat P(C_i)=\frac{N_i}{N}
$$

En multipliant la densité de classe par son prior, $N_i$ se simplifie. On choisit la classe avec le score le plus élevé.

Score discriminant : $h_i(x)$

$$
\qquad h_i(x)=\hat p(x\mid C_i)\hat P(C_i)
=\frac{1}{Nh^D}\sum_{t=1}^{N}
K\!\left(\frac{x-x^t}{h}\right)r_i^t
$$

## $k$-plus proches voisins

En une dimension, les $k$-PPV adaptent la largeur de la fenêtre à la densité locale. $d_k(x)$ est la distance de $x$ à son $k$-ième voisin.

Nombre de voisins : $k$  
Distance au $k$-ième voisin : $d_k(x)$

$$
\qquad \hat p(x)=\frac{k}{2N\,d_k(x)}
$$

Cette formule utilise une boîte de largeur $2d_k(x)$ qui contient $k$ données. Pour classer, on choisit l’étiquette majoritaire parmi les $k$ voisins. Un petit $k$ donne des frontières précises mais sensibles aux données; un grand $k$ lisse les frontières.

**Distances.** Une distance de Minkowski permet de contrôler la contribution des dimensions.

Distance de Minkowski : $D_p(x,y)$  
Nombre de dimensions : $D$  
Paramètre de distance : $p$

$$
\qquad D_p(x,y)=\left(\sum_{j=1}^{D}|x_j-y_j|^p\right)^{1/p}
$$

$p=1$ donne la distance de Manhattan; $p=2$ donne la distance euclidienne. Les distances dépendent de l’échelle des caractéristiques. Il faut normaliser les données si leurs échelles sont différentes.

### Bornes d’erreur du classifieur $k$-PPV

Erreur de Bayes : $E_{\text{Bayes}}$, l’erreur minimale si les vraies densités sont connues  
Erreur du classifieur à un voisin : $E_{1\text{-PPV}}$  
Erreur du classifieur à $k$ voisins : $E_{k\text{-PPV}}$

$$
\qquad E_{1\text{-PPV}}\leq2E_{\text{Bayes}}
\quad\text{quand }N\to\infty
$$

$$
\qquad E_{k\text{-PPV}}\to E_{\text{Bayes}}
\quad\text{quand }k\to\infty\text{ et }N\to\infty
$$

Le classifieur à un voisin a donc une erreur au plus deux fois l’erreur optimale dans la limite. Avec assez de données, augmenter $k$ rapproche l’erreur de l’erreur de Bayes.

## Évaluation et sélection des données

Le classifieur $k$-PPV ne construit pas un modèle paramétrique : l’entraînement consiste surtout à stocker les données. La validation **leave-one-out** prédit chaque observation à partir des autres observations, sans inclure l’observation testée parmi ses voisins.

La condensation de Hart conserve les prototypes qui aident au classement. L’édition de Wilson retire des observations mal classées par leurs voisins; elle peut réduire le bruit.
