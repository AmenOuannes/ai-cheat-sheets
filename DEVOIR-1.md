# Notions Fondamentales : Estimation Paramétrique, Complexité et Décision avec Rejet

Guide de révision basé sur trois exercices pratiques d'apprentissage automatique :
1. Estimation de paramètres et propriétés statistiques des estimateurs (Maximum de Vraisemblance).
2. Contrôle de complexité des classifieurs gaussiens et compromis biais-variance.
3. Théorie bayésienne de la décision et minimisation du risque avec option de rejet.

---

## 1. Estimation par Maximum de Vraisemblance (MLE) et Biais

### Objectif
Apprendre à dériver analytiquement l'estimateur des paramètres d'une distribution statistique à partir d'un échantillon indépendant et identiquement distribué ($i.i.d.$), puis déterminer théoriquement si cet estimateur est non biaisé ou asymptotiquement non biaisé.

### Démarche de dérivation (Méthodologie standard)
Pour un échantillon $\mathcal{X} = \{x^t\}_{t=1}^N$ suivant une densité paramétrée par $\theta$ :

1. **Fonction de vraisemblance** : produit des densités marginales conditionnelles :
   $$L(\theta) = \prod_{t=1}^N p(x^t \mid \theta)$$
2. **Log-vraisemblance** : application du logarithme népérien pour convertir le produit en somme :
   $$\ell(\theta) = \ln L(\theta) = \sum_{t=1}^N \ln p(x^t \mid \theta)$$
3. **Condition du premier ordre** : annulation du gradient par rapport aux paramètres :
   $$\frac{\partial \ell(\theta)}{\partial \theta} = 0 \implies \hat{\theta}_{\text{MLE}}$$
4. **Condition du second ordre** : vérification de la concavité (dérivée seconde strictement négative pour un scalaire, matrice hessienne définie négative en multidimensionnel).

### Notions clés sur le biais et l'inégalité de Jensen
- **Biais d'un estimateur** :
  $$\mathrm{Biais}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta$$
- **Inégalité de Jensen** :
  Si $g$ est une fonction convexe, alors $\mathbb{E}[g(U)] \ge g(\mathbb{E}[U])$.
  *Cas classique (loi exponentielle, loi de Bernoulli)* : comme la fonction inverse $g(u) = \frac{1}{u}$ est strictement convexe pour $u > 0$, estimer un paramètre d'échelle/taux via l'inverse de la moyenne empirique introduit systématiquement un biais positif :
  $$\mathbb{E}\left[\frac{1}{\bar{x}}\right] > \frac{1}{\mathbb{E}[\bar{x}]} \implies \mathbb{E}[\hat{\lambda}] > \lambda$$
  L'estimateur est donc **biaisé pour un échantillon fini**, mais reste **asymptotiquement non biaisé** et convergent ($\lim_{N \to \infty} \mathbb{E}[\hat{\lambda}] = \lambda$).

```python
import numpy as np


def estimateur_mle_inverse_moyenne(echantillon):
    """Calcule l'estimateur MLE basé sur l'inverse de la moyenne empirique."""
    return float(1.0 / np.mean(echantillon))


def evaluer_biais_empirique(echantillons, vraie_valeur):
    """Mesure l'espérance empirique sur R répétitions d'échantillons (R, N)

    et calcule le biais numérique.
    """
    estimations = 1.0 / np.mean(echantillons, axis=1)
    esperance_mesuree = float(np.mean(estimations))
    biais = esperance_mesuree - vraie_valeur
    return esperance_mesuree, biais
```

---

## 2. Modèles Génératifs Gaussiens et Compromis Biais-Variance

### Objectif
Comprendre l'impact des contraintes géométriques imposées sur la matrice de covariance d'un classifieur bayésien génératif (QDA vs LDA vs Naive Bayes). Observer comment la taille du jeu d'entraînement modifie le modèle optimal selon le compromis biais-variance.

### Hiérarchie des contraintes de covariance ($K$ classes, $d$ dimensions)

1. **`full` (Quadratic Discriminant Analysis - QDA)** :
   - Frontières de décision quadratiques.
   - Matrices $\boldsymbol{\Sigma}_i$ libres et distinctes par classe.
   - Paramètres de covariance : $K \times \frac{d(d+1)}{2}$.
2. **`shared` (Linear Discriminant Analysis - LDA)** :
   - Frontières de décision linéaires (hyperplans).
   - Matrice $\boldsymbol{\Sigma}$ commune à toutes les classes (moyenne pondérée par effectifs).
   - Paramètres de covariance : $\frac{d(d+1)}{2}$.
3. **`diag` (Gaussian Naive Bayes avec covariance partagée)** :
   - Densités ellipsoïdales alignées sur les axes principaux.
   - Hypothèse d'indépendance conditionnelle des variables.
   - Paramètres de covariance : $d$.
4. **`isotropic` (Plus proches centroïdes / Mahalanobis sphérique)** :
   - Densités hypersphériques de variance identique sur toutes les directions ($\sigma^2 \mathbf{I}$).
   - Paramètres de covariance : $1$.

### Règle générale du dénombrement des paramètres
$$\text{Total} = \underbrace{(K - 1)}_{\text{a priori } P(C_k)} + \underbrace{K \cdot d}_{\text{vecteurs moyennes } \boldsymbol{\mu}_k} + \underbrace{N_{\text{cov}}}_{\text{paramètres de covariance}}$$

### Lois régissant le compromis Biais-Variance
- **L'erreur d'entraînement $E(h \mid \mathcal{X})$ est un indicateur trompeur** : un modèle plus complexe aura toujours une erreur d'entraînement inférieure ou égale à celle d'un modèle contraint, car il sur-ajuste le bruit d'échantillonnage.
- **Régime de petit échantillon ($N \ll \text{paramètres}$)** :
  L'erreur d'estimation (variance) domine l'erreur d'approximation (biais). Les modèles simplifiés (`shared`, `diag`) surclassent le modèle `full` en généralisation car leur biais inductif empêche la sur-interprétation du bruit.
- **Régime de grand échantillon ($N \gg \text{paramètres}$)** :
  La variance converge vers zéro. Le modèle `full` domine car son faible biais d'approximation capture fidèlement les véritables corrélations entre variables sans pénalité de variance.

```python
import numpy as np
from scipy.stats import multivariate_normal


class ClassifieurGaussienGenerique:

    def __init__(self, mode_cov="full"):
        self.mode_cov = mode_cov

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        K, (N, d) = len(self.classes_), X.shape

        self.priors_ = np.zeros(K)
        self.moyennes_ = np.zeros((K, d))
        cov_distinctes = np.zeros((K, d, d))
        cov_partagee = np.zeros((d, d))

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            N_c = len(X_c)
            self.priors_[i] = N_c / N
            self.moyennes_[i] = np.mean(X_c, axis=0)
            diff = X_c - self.moyennes_[i]
            cov_c = (diff.T @ diff) / N_c
            cov_distinctes[i] = cov_c
            cov_partagee += (N_c / N) * cov_c

        # Application des contraintes géométriques
        if self.mode_cov == "full":
            self.covariances_ = cov_distinctes
        elif self.mode_cov == "shared":
            self.covariances_ = np.repeat(
                cov_partagee[np.newaxis, :, :], K, axis=0
            )
        elif self.mode_cov == "diag":
            cov_d = np.diag(np.diag(cov_partagee))
            self.covariances_ = np.repeat(cov_d[np.newaxis, :, :], K, axis=0)
        elif self.mode_cov == "isotropic":
            cov_iso = (np.trace(cov_partagee) / d) * np.eye(d)
            self.covariances_ = np.repeat(cov_iso[np.newaxis, :, :], K, axis=0)
        return self

    def predict_proba(self, X):
        K = len(self.classes_)
        conjointes = np.zeros((X.shape[0], K))
        for i in range(K):
            densite = multivariate_normal.pdf(
                X, mean=self.moyennes_[i], cov=self.covariances_[i]
            )
            conjointes[:, i] = densite * self.priors_[i]
        return conjointes / np.sum(conjointes, axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
```

---

## 3. Théorie Bayésienne de la Décision avec Option de Rejet

### Objectif
Formaliser la prise de décision en présence d'incertitude critique, où s'abstenir de classer (action de rejet) engendre un coût fixe inférieur à celui d'une erreur d'assignation.

### Modélisation du Risque Espéré
Soit un ensemble de $K$ actions de classement $\{\alpha_1, \dots, \alpha_K\}$ et une action de rejet $\alpha_{K+1}$.
La fonction de perte zéro-un avec rejet est :
$$\mathcal{L}(\alpha_i, C_j) = \begin{cases} 
0 & \text{si } i = j \quad \text{(décision correcte)} \\
\lambda & \text{si } i = K+1 \quad \text{(action de rejet)} \\
1 & \text{si } i \neq j \text{ et } i \le K \quad \text{(erreur de classement)}
\end{cases}$$

Le risque conditionnel espéré $R(\alpha \mid \mathbf{x}) = \sum_{j=1}^K \mathcal{L}(\alpha, C_j) P(C_j \mid \mathbf{x})$ vaut :
- **Pour le rejet** :
  $$R(\alpha_{K+1} \mid \mathbf{x}) = \sum_{j=1}^K \lambda P(C_j \mid \mathbf{x}) = \lambda \underbrace{\sum_{j=1}^K P(C_j \mid \mathbf{x})}_{1} = \lambda$$
- **Pour un classement standard $\alpha_i$** :
  $$R(\alpha_i \mid \mathbf{x}) = \sum_{j \neq i} 1 \cdot P(C_j \mid \mathbf{x}) + 0 \cdot P(C_i \mid \mathbf{x}) = 1 - P(C_i \mid \mathbf{x})$$

### Règle de décision optimale de Bayes
On choisit l'action qui minimise le risque espéré :
$$\text{Rejeter } \iff R(\alpha_{K+1} \mid \mathbf{x}) < \min_{i \in \{1,\dots,K\}} R(\alpha_i \mid \mathbf{x})$$
$$\lambda < 1 - \max_{j} P(C_j \mid \mathbf{x}) \iff \max_{j} P(C_j \mid \mathbf{x}) < 1 - \lambda$$

- Si $\max_j P(C_j \mid \mathbf{x}) \ge 1 - \lambda$ : Prédire $\arg\max_j P(C_j \mid \mathbf{x})$.
- Si $\max_j P(C_j \mid \mathbf{x}) < 1 - \lambda$ : Déclencher le rejet (étiquette `-1`).

### Borne théorique absolue de non-rejet
Comme les probabilités a posteriori somment à $1$ sur les $K$ classes :
$$\max_{j \in \{1,\dots,K\}} P(C_j \mid \mathbf{x}) \ge \frac{1}{K}$$
L'inégalité de rejet $\max_j P(C_j \mid \mathbf{x}) < 1 - \lambda$ impose donc :
$$1 - \lambda > \frac{1}{K} \implies \lambda < 1 - \frac{1}{K}$$

**Conséquence** :
- Pour $\lambda \ge 1 - \frac{1}{K}$, aucun point de l'espace ne peut être rejeté. Rejeter reviendrait à payer un coût supérieur à l'erreur moyenne sous incertitude complète.
- En pratique, le taux de rejet s'annule souvent **avant** cette borne théorique sur un échantillon d'évaluation fini, car il est peu probable d'observer des points tombant exactement sur le centroïde de conflit maximal où $P(C_1 \mid \mathbf{x}) = \dots = P(C_K \mid \mathbf{x}) = \frac{1}{K}$.

```python
import numpy as np


def decision_avec_rejet(posteriors, classes, lambda_rejet):
    """posteriors : matrice (N, K) des probabilités a posteriori normalisées.

    classes    : tableau (K,) des noms ou identifiants de classes.
    lambda_rejet: coût numérique d'un rejet (float). Retourne   : vecteur (N,)
    avec la classe prédite ou -1 en cas de rejet.
    """
    max_proba = np.max(posteriors, axis=1)
    meilleure_classe = classes[np.argmax(posteriors, axis=1)]

    decisions = np.array(meilleure_classe, copy=True)
    seuil_certitude = 1.0 - lambda_rejet
    decisions[max_proba < seuil_certitude] = -1
    return decisions


def calculer_cout_moyen(y_true, y_pred, lambda_rejet):
    """Mesure le risque moyen empirique selon la fonction de perte avec rejet."""
    N = len(y_true)
    masque_rejet = y_pred == -1
    nb_rejets = np.sum(masque_rejet)

    # Erreurs parmi les instances classées
    masque_classes = ~masque_rejet
    nb_erreurs = np.sum(y_pred[masque_classes] != y_true[masque_classes])

    # Le coût est toujours normalisé par la taille totale N
    cout = (nb_erreurs + lambda_rejet * nb_rejets) / N
    return float(cout)
```
