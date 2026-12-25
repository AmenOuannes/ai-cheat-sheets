## Q1A — Noyaux et fonctions de base

```python
import numpy

def noyau_polynomial(A, B, degre, c):
    return (A @ B.T + c) ** degre

def noyau_gaussien(A, B, sigma):
    d2 = numpy.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
    return numpy.exp(-d2 / (2 * sigma ** 2))

def distance_noyau(A, B, noyau):
    return numpy.diag(noyau(A, A))[:, None] + numpy.diag(noyau(B, B))[None, :] - 2 * noyau(A, B)

def kppv_noyau(X_app, y_app, X_test, k, noyau):
    d2 = distance_noyau(X_test, X_app, noyau)
    voisins = numpy.argsort(d2, axis=1, kind="stable")[:, :k]
    return numpy.array([numpy.bincount(y_app[ix]).argmax() for ix in voisins], dtype=int)
```

## Q1B — Le XOR

Les points de classe 0, $(-1,-1)$ et $(1,1)$, ont le même milieu $(0,0)$ que les points de classe 1, $(-1,1)$ et $(1,-1)$. Aucun discriminant linéaire ne peut donc séparer strictement les deux classes.

Choisissons $\phi(x_1,x_2)=(x_1,x_2,x_1x_2)$. Dans l’ordre de `XOR_X`, les points transformés sont $(-1,-1,1)$, $(-1,1,-1)$, $(1,-1,-1)$ et $(1,1,1)$. Avec $\mathbf{w}=(0,0,-1)$ et $w_0=0$, $h(\phi(\mathbf{x}))=-x_1x_2$. Les signes sont $-1,+1,+1,-1$, ce qui correspond aux étiquettes $0,1,1,0$.

## Q1C — Ce que dit la matrice de Gram

| Noyau | Plus petite valeur propre de $G$ | Distances au carré négatives hors diagonale |
|---|---:|---:|
| Produit scalaire | $-1,54266737996\times10^{-14}$ | 0 |
| Polynomial, degré 3, $c=1$ | $-7,41532620147\times10^{-14}$ | 0 |
| Gaussien, $\sigma=0,5$ | $-6,36018658213\times10^{-15}$ | 0 |
| Sigmoïdal | $-11,4647285342$ | 1822 |

Les valeurs propres proches de \(10^{-14}\) sont des erreurs d’arrondi numérique et sont pratiquement nulles. Le noyau sigmoïdal a une valeur propre nettement négative et produit 1822 distances au carré négatives hors diagonale. Sur ces données, il ne définit donc pas une distance valide dans un espace de noyau.

## Q1D — Le voisinage sous noyau gaussien

| Noyau | Erreur de test avec $k=3$ |
|---|---:|
| Produit scalaire | 0,068 |
| Gaussien, $\sigma=0,1$ | 0,068 |
| Gaussien, $\sigma=0,5$ | 0,068 |
| Gaussien, $\sigma=3$ | 0,068 |
| Polynomial, degré 3, $c=1$ | 0,068 |

Le noyau polynomial produit **14 prédictions différentes** de celles du produit scalaire.

Pour le noyau gaussien, $K(a,a)=K(b,b)=1$, donc

$$
d^2(a,b)=2-2\exp\left(-\frac{\|a-b\|^2}{2\sigma^2}\right).
$$

Pour tout $\sigma>0$, cette expression croît strictement avec $\|a-b\|^2$. Les voisins restent donc dans le même ordre que pour le produit scalaire, et les quatre premières erreurs sont identiques. Le noyau polynomial ne préserve pas cet ordre; il peut changer les voisins et les prédictions, même si son erreur totale est ici la même.

## Q2A — Discriminant à noyau et descente du gradient

```python
import numpy

def cout_gradient_charniere(alpha, w0, K, r, lam):
    h = K @ (alpha * r) + w0
    marges = r * h
    actives = marges < 1
    n = len(r)
    cout = numpy.maximum(0, 1 - marges).mean() + lam * alpha.sum()
    g_alpha = lam - r * (K.T @ (r * actives)) / n
    g_w0 = -numpy.sum(r * actives) / n
    return cout, g_alpha, g_w0

def descente_projetee(cout_et_gradient, n, eta, epoques):
    alpha = numpy.zeros(n)
    w0 = 0.0
    cout, g_alpha, g_w0 = cout_et_gradient(alpha, w0)
    historique = [cout]
    for _ in range(epoques):
        alpha = numpy.maximum(0, alpha - eta * g_alpha)
        w0 -= eta * g_w0
        cout, g_alpha, g_w0 = cout_et_gradient(alpha, w0)
        historique.append(cout)
    return alpha, w0, numpy.array(historique)

def predire(K_test, alpha, w0, r_app):
    h = K_test @ (alpha * r_app) + w0
    return numpy.where(h >= 0, 1, -1)
```

## Q2B — Le tableau de $\lambda$

| $\lambda$ | Coefficients $\alpha$ exactement nuls | Erreur d’apprentissage | Erreur de validation | Coût final |
|---:|---:|---:|---:|---:|
| 0 | 1 | 8,5 % | 9,6 % | 0,225605799 |
| 0,002 | 71 | 9,5 % | 10,4 % | 0,289174287 |
| 0,005 | 82 | 13,0 % | 12,2 % | 0,332600473 |
| 0,01 | 96 | 12,0 % | 12,7 % | 0,377475464 |
| 0,05 | 167 | 15,5 % | 14,4 % | 0,582619039 |
| 0,1 | 185 | 18,0 % | 17,15 % | 0,736512143 |

Quand $\lambda$ augmente, le nombre de coefficients $\alpha$ exactement nuls passe de 1 à 185. La pénalité $l_1$ ajoute $\lambda$ au gradient de chaque coefficient; lorsqu’une mise à jour le rend négatif, la projection le fixe exactement à zéro. Sur ces données, l’erreur de validation augmente de 9,6 % à 17,15 %. $\lambda$ règle le compromis entre un modèle plus parcimonieux et une erreur de validation plus faible; parmi les valeurs testées, $\lambda=0$ donne l’erreur de validation la plus faible.

## Q2C — L’oscillation du coût

Pour $\lambda=0,01$, le coût initial est 1, le coût final est 0,3774754643 et le coût remonte pendant 865 époques. La perte charnière change de pente quand une donnée entre dans la marge ou en sort; avec un pas fixe, une mise à jour peut alors faire monter le coût à l’époque suivante. À l’inverse, la quadratique convexe du test a un gradient continu et, avec un pas assez petit, son coût ne remonte pas. La descente progresse quand même globalement : le coût final reste inférieur au coût initial.

## Q2D — La contrainte $\alpha^t \geq 0$

Dans la formulation duale du SVM, les coefficients $\alpha$ sont non négatifs parce qu’ils sont les multiplicateurs de contraintes d’inégalité. Ici, la descente impose $\alpha\geq0$ par projection après chaque mise à jour, même si le critère optimisé n’est pas exactement celui du SVM dual. Si $\alpha^t=0$, la donnée $x^t$ ne contribue pas directement à la somme qui définit le discriminant appris.

## Q3A — Rétropropagation

```python
import numpy

def propagation_avant(X, W1, W2, activation):
    Z1 = X @ W1[:, 1:].T + W1[:, 0]
    if activation == "sigmoide":
        Y1 = 1 / (1 + numpy.exp(-Z1))
    else:
        Y1 = numpy.tanh(Z1)
    Z2 = Y1 @ W2[:, 1:].T + W2[:, 0]
    if activation == "sigmoide":
        Y2 = 1 / (1 + numpy.exp(-Z2))
    else:
        Y2 = numpy.tanh(Z2)
    return Y1, Y2

def cout_gradient_pmc(W1, W2, X, R, activation):
    Y1, Y2 = propagation_avant(X, W1, W2, activation)
    n = len(X)
    cout = numpy.sum((R - Y2) ** 2) / (2 * n)
    if activation == "sigmoide":
        derivee_Y2 = Y2 * (1 - Y2)
        derivee_Y1 = Y1 * (1 - Y1)
    else:
        derivee_Y2 = 1 - Y2 ** 2
        derivee_Y1 = 1 - Y1 ** 2
    delta2 = (Y2 - R) * derivee_Y2
    delta1 = (delta2 @ W2[:, 1:]) * derivee_Y1
    X_biais = numpy.column_stack((numpy.ones(n), X))
    Y1_biais = numpy.column_stack((numpy.ones(n), Y1))
    G1 = delta1.T @ X_biais / n
    G2 = delta2.T @ Y1_biais / n
    return cout, G1, G2

def descente_pmc(cout_et_gradient, W1, W2, eta, epoques):
    A, B = W1.copy(), W2.copy()
    cout, G1, G2 = cout_et_gradient(A, B)
    historique = [cout]
    for _ in range(epoques):
        A -= eta * G1
        B -= eta * G2
        cout, G1, G2 = cout_et_gradient(A, B)
        historique.append(cout)
    return A, B, numpy.array(historique)

def verifier_gradient(cout_et_gradient, W1, W2, h):
    _, G1, G2 = cout_et_gradient(W1, W2)
    ecart_max = 0.0
    for indice in numpy.ndindex(W1.shape):
        plus, moins = W1.copy(), W1.copy()
        plus[indice] += h
        moins[indice] -= h
        estimation = (cout_et_gradient(plus, W2)[0] - cout_et_gradient(moins, W2)[0]) / (2 * h)
        ecart_max = max(ecart_max, abs(estimation - G1[indice]))
    for indice in numpy.ndindex(W2.shape):
        plus, moins = W2.copy(), W2.copy()
        plus[indice] += h
        moins[indice] -= h
        estimation = (cout_et_gradient(W1, plus)[0] - cout_et_gradient(W1, moins)[0]) / (2 * h)
        ecart_max = max(ecart_max, abs(estimation - G2[indice]))
    echelle = max(numpy.max(numpy.abs(G1)), numpy.max(numpy.abs(G2)))
    return float(ecart_max / echelle)
```

## Q3B — Capacité et nombre de neurones cachés

| Neurones cachés $H$ | Erreur de classement sur la validation |
|---:|---:|
| 1 | 34,35 % |
| 2 | 16,60 % |
| 3 | 0,45 % |
| 5 | 0,45 % |
| 10 | 0,25 % |

L’erreur de validation baisse fortement de 34,35 % avec un neurone caché à 0,45 % avec trois neurones. Elle reste à 0,45 % avec cinq neurones, puis baisse à 0,25 % avec dix neurones. Dans le plan d’entrée, chaque neurone caché sigmoïde produit une transition de part et d’autre d’une droite. La combinaison de plusieurs neurones permet de construire une frontière de décision courbée, mieux adaptée à la séparation d’un disque et d’un anneau.

## Q3C — La règle du delta pour tanh

Pour $f(a)=\tanh(a)$, $f'(a)=1-\tanh^2(a)=1-y^2$, où $y=f(a)$.

Pour un neurone de sortie $j$, avec $e_j^t=\tilde r_j^t-y_j^t$ :

$$
\delta_j^t=e_j^t\left(1-(y_j^t)^2\right).
$$

Pour un neurone caché $i$ :

$$
\delta_i^t=\left(1-(y_i^t)^2\right)\sum_j w_{ji}\delta_j^t,
$$

où \(w_{ji}\) relie le neurone caché \(i\) au neurone de sortie \(j\), sans inclure le poids du biais. Par rapport à la sigmoïde, seul le facteur de dérivée change : \(y(1-y)\) devient \(1-y^2\). La structure de la rétropropagation reste la même : on calcule les deltas en sortie, puis on les transmet à la couche cachée par les poids de la couche suivante.

## Q3D — Le critère d’arrêt

| Mesure | Résultat |
|---|---:|
| Époque du coût de validation minimal | 808 |
| Coût de validation minimal | 0,0924429390 |
| Coût de validation à l’époque 5000 | 0,1467900636 |
| Coût d’apprentissage à l’époque 5000 | 0,0190379447 |

Le coût de validation atteint son minimum après 808 pas, puis remonte jusqu’à la dernière époque, tandis que le coût d’apprentissage final est beaucoup plus faible. Cet écart indique que le réseau s’ajuste aux données d’apprentissage sans mieux généraliser. Le critère d’arrêt justifié est l’arrêt anticipé selon le coût de validation, en conservant les poids de l’époque 808 plutôt que ceux de l’époque 5000.

## Q4A — SVM en pratique

```python
import numpy
from sklearn.svm import SVC

def balayage_svm(X_app, y_app, X_val, y_val, grille_C, grille_sigma):
    lignes = []
    for C in grille_C:
        for sigma in grille_sigma:
            modele = SVC(C=float(C), kernel="rbf", gamma=1.0 / (2.0 * float(sigma) ** 2))
            modele.fit(X_app, y_app)
            lignes.append([
                modele.n_support_.sum(),
                1.0 - modele.score(X_app, y_app),
                1.0 - modele.score(X_val, y_val),
            ])
    return numpy.array(lignes)

def meilleur_couple(tableau, grille_C, grille_sigma):
    indice = numpy.argmin(tableau[:, 2])
    i_C, i_sigma = divmod(indice, len(grille_sigma))
    return float(grille_C[i_C]), float(grille_sigma[i_sigma])
```

## Q4B — Les vecteurs de support

Chaque case indique : vecteurs de support / erreur d’apprentissage / erreur de validation.

| $C \backslash \sigma$ | 0,05 | 0,1 | 0,3 | 1 | 3 |
|---|---|---|---|---|---|
| 0,01 | 400 / 5,50 % / 12,95 % | 400 / 6,25 % / 8,75 % | 400 / 12,00 % / 12,15 % | 400 / 15,00 % / 15,10 % | 400 / 15,50 % / 15,45 % |
| 0,1 | 400 / 5,50 % / 12,95 % | 359 / 6,25 % / 9,15 % | 196 / 9,50 % / 9,50 % | 226 / 14,50 % / 14,65 % | 380 / 16,50 % / 15,90 % |
| 1 | 315 / 4,25 % / 10,45 % | 195 / 5,50 % / 8,90 % | 107 / 7,50 % / 8,95 % | 150 / 13,50 % / 13,85 % | 207 / 14,25 % / 14,80 % |
| 10 | 288 / 1,75 % / 11,70 % | 163 / 5,00 % / 9,95 % | 86 / 6,50 % / 8,40 % | 126 / 10,75 % / 11,50 % | 144 / 14,00 % / 14,45 % |
| 100 | 270 / 0,75 % / 11,80 % | 143 / 3,50 % / 10,35 % | 77 / 6,00 % / 9,20 % | 103 / 7,75 % / 9,65 % | 131 / 14,00 % / 14,70 % |

À $\sigma$ fixé, le nombre de vecteurs de support diminue généralement quand $C$ augmente. Dans un SVM à marges douces, un $C$ plus grand pénalise davantage les violations de marge : le modèle s’ajuste mieux aux données d’apprentissage et moins de points participent à la définition de la frontière. À $C=0,01$, les violations coûtent peu; les marges douces englobent ici les 400 données d’apprentissage, qui deviennent toutes des vecteurs de support.

## Q4C — Le surapprentissage

Le couple $C=100$ et $\sigma=0,05$ donne la plus faible erreur d’apprentissage : 0,75 %, contre 11,80 % en validation. Un petit $\sigma$ rend l’influence de chaque donnée très locale et permet une frontière de décision complexe. Un grand $C$ pénalise fortement les violations de marge; le SVM s’ajuste alors aussi au bruit de l’apprentissage, ce qui explique l’écart avec la validation. Pour s’éloigner de ce surapprentissage dans la grille, il faut diminuer $C$ et augmenter $\sigma$ vers des valeurs intermédiaires.

## Q4D — Deux critères, un même noyau

Les deux méthodes utilisent le même noyau gaussien, une perte liée à la marge et un discriminant construit à partir des données d’apprentissage. Dans l’exercice 2, le critère ajoute la pénalité $\lambda\sum_t\alpha^t$ et impose $\alpha^t\geq0$ par projection pendant une descente du gradient. Le SVM à marges douces régularise la norme du discriminant et résout un problème quadratique dual où les coefficients respectent notamment $0\leq\alpha^t\leq C$. Un $\lambda$ plus grand et un $C$ plus petit renforcent tous deux la régularisation, mais leurs valeurs ne sont pas directement équivalentes.

## Q4E — Le test apparié

Le couple optimal de la grille est $C=10$ et $\sigma=0,3$.

| Couple comparé à l’optimum | $n_{ab}$ | $n_{ba}$ | $z$ |
|---|---:|---:|---:|
| $C=1,\ \sigma=0,3$ | 23 | 12 | 1,859339 |
| $C=100,\ \sigma=0,3$ | 34 | 18 | 2,218801 |

Au seuil de 5 %, $C=1$ ne se distingue pas de l’optimum, car $|z|<1,96$. En revanche, $C=100$ fait significativement moins bien que l’optimum, car $z>1,96$. La plus faible erreur dans une recherche en grille ne prouve donc pas que le couple retenu est meilleur que tous ses voisins.
