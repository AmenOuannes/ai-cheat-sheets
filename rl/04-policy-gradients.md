# Apprentissage par renforcement : recherche de politique et gradient de politique

> Résumé du module « Apprentissage par renforcement appliqué — Méthodes approximatives et DRL » (rév. 3.6), sections sur la recherche de politique. Auteur : Brahim Chaib-draa. Synthèse et diapositives : Luc Coupal, GLO-7050, Université Laval. Voir [sources.md](sources.md).
>
> Prérequis : [03-function-approximation-and-dqn.md](03-function-approximation-and-dqn.md) (approximateurs, sur politique et hors politique).

## 1. Méthodes par recherche de politique

### 1.1 Principe

L'algorithme apprend **explicitement** $\pi^\star$, sans passer par $V^\pi$ ni $Q^\pi$. C'est un **problème d'optimisation** : on définit un objectif et on choisit une méthode d'optimisation.

**Idées clés :**

1. Représenter $\pi(\mathbf{a}\mid\mathbf{s})\approx\hat\pi_\theta(\mathbf{a}\mid\mathbf{s})$ par un approximateur de paramètres $\theta$.
2. Définir un objectif qui mesure la **qualité** de $\hat\pi_\theta$. Exemple, cas épisodique : $J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[G(\tau)]$.
3. Trouver le $\theta^\star$ qui maximise $J(\theta)$.

```math
\theta^\star=\arg\max_\theta J(\theta)
=\arg\max_\theta\mathbb{E}_{\tau\sim\pi_\theta}\bigl[G(\tau)\bigr]
=\arg\max_\theta\sum_{t=1}^{T}\mathbb{E}_{(\mathbf{s}_t,\mathbf{a}_t,\mathbf{s}_{t+1})\sim\pi_\theta(\tau)}\bigl[r(\mathbf{s}_t,\mathbf{a}_t,\mathbf{s}_{t+1})\bigr]
```

| Avantages | Inconvénient |
|---|---|
| Efficace en **haute dimension** | Converge en général vers un **optimum local** |
| Gère les **actions continues** | |
| Peut apprendre une politique **stochastique** | |

### 1.2 Avec ou sans gradient

Le problème d'optimisation de la politique se résout de deux façons :

- **Avec gradient** (*policy gradient*) : c'est ce que ce chapitre couvre.
- **Sans gradient** (*gradient-free*) : *hill climbing*, recuit simulé (*simulated annealing*), algorithme génétique ou stratégie évolutive (ES), entropie croisée (CEM).

L'approche sans gradient peut être plus adaptée dans certains cas, par exemple quand la politique n'est **pas différentiable**.

---

## 2. Gradient de politique (*policy gradient*)

### 2.1 Hypothèses

1. La politique $\hat\pi_\theta$ est **différentiable** en $\theta$.
2. On sait calculer le gradient $\nabla_\theta\hat\pi_\theta(\mathbf{a}\mid\mathbf{s})$.

En pratique on utilise une politique **stochastique**, pour ses bonnes propriétés.

### 2.2 Politique stochastique paramétrée

```math
\pi_\theta(\mathbf{a}\mid\mathbf{s})=\mathbb{P}\bigl[A_t=\mathbf{a}\mid S_t=\mathbf{s},\theta\bigr]
```

**Propriétés :**

- fonction lisse et continue, donc différentiable;
- gère les **actions continues**;
- gère le cas où deux actions ont la **même valeur**.

**Exemple pour des actions continues** : une gaussienne dont la moyenne est donnée par un réseau, $\mu_\theta(\mathbf{s})$ :

```math
\pi_\theta(\mathbf{a}\mid\mathbf{s})=\mathcal{N}\bigl(\mu_\theta(\mathbf{s}),\Sigma^2\bigr)
```

**Note :** la diapositive écrit la densité sous la forme $\frac{1}{\sqrt{2\pi\Sigma^2}}\exp\bigl(\frac{(\mathbf{a}-\mu_\theta)^2}{\Sigma^2}\bigr)$, sans le signe moins et sans le facteur $\tfrac12$ de la loi normale. Ici, on utilise la notation $\mathcal{N}$, qui est correcte.

---

## 3. REINFORCE (Monte-Carlo policy gradient)

> « C'est une formalisation de la notion d'essai et erreur. » — Sergey Levine (cité dans la source)

**Idée :** donner à chaque trajectoire échantillonnée un **poids** selon sa qualité. Plus le retour est élevé, plus le poids est grand.

### 3.1 Obtenir le gradient

**Enjeu 1 :** on veut $\nabla_\theta J(\theta)$ pour savoir dans quelle direction monter. On dérive directement la politique.

```math
\begin{aligned}
\nabla_\theta J(\theta)&=\nabla_\theta\,\mathbb{E}_{\tau\sim\pi_\theta(\tau)}[G(\tau)]
=\int\nabla_\theta\pi_\theta(\tau)\,G(\tau)\,d\tau\\
&=\int\pi_\theta(\tau)\,\nabla_\theta\log\pi_\theta(\tau)\,G(\tau)\,d\tau
\qquad\bigl(\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\log\pi_\theta\bigr)\\
&=\mathbb{E}_{\tau\sim\pi_\theta(\tau)}\bigl[\nabla_\theta\log\pi_\theta(\tau)\,G(\tau)\bigr]
\end{aligned}
```

**Dérivation complète.** On a $\pi_\theta(\tau)=p(\mathbf{s}_1)\prod_{t=1}^{T}\pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)\,p(\mathbf{s}_{t+1}\mid\mathbf{s}_t,\mathbf{a}_t)$. Comme $\log(AB)=\log A+\log B$ :

```math
\nabla_\theta\log\pi_\theta(\tau)
=\nabla_\theta\Bigl(\log p(\mathbf{s}_1)+\sum_{t=1}^{T}\log\pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)+\log p(\mathbf{s}_{t+1}\mid\mathbf{s}_t,\mathbf{a}_t)\Bigr)
=\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)
```

Les termes qui ne dépendent pas de $\theta$ disparaissent. On obtient :

```math
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta(\tau)}\Bigl[\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)\,G(\tau)\Bigr]
```

**Observation :** on n'a **pas besoin du modèle** $p$. Il suffit de la politique $\pi_\theta$ et des récompenses.

### 3.2 Estimer l'objectif et le gradient

**Enjeu 2 :** il faut évaluer $J(\theta)$. Les trajectoires possibles sont trop nombreuses : on les **échantillonne** en exécutant la politique courante. C'est un estimé de Monte-Carlo, avec $N$ trajectoires :

```math
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta(\tau)}\Bigl[\sum_{t=1}^{T}r(\mathbf{s}_t,\mathbf{a}_t)\Bigr]\approx\frac1N\sum_{i=1}^{N}\sum_{t=1}^{T}r_t^{(i)}
```

```math
\nabla_\theta J(\theta)\approx\frac1N\sum_{i=1}^{N}\Bigl(\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta\bigl(\mathbf{a}_t^{(i)}\mid\mathbf{s}_t^{(i)}\bigr)\Bigr)\Bigl(\sum_{t=1}^{T}r_t^{(i)}\Bigr)
=\frac1N\sum_{i=1}^{N}\nabla_\theta\log\pi_\theta\bigl(\tau^{(i)}\bigr)\,G\bigl(\tau^{(i)}\bigr)
```

### 3.3 L'algorithme

Caractéristiques : apprentissage **hors ligne** (par lots de trajectoires complètes) et **sur politique**. Il optimise une politique stochastique, représentée par un réseau (le *policy network*). La mise à jour est une **montée de gradient** :

```math
\theta_{k+1}\leftarrow\theta_k+\alpha\,\nabla_\theta J(\theta_k)
```

```text
Soit un réseau de politique π̂_θ(a|s), un lot D de trajectoires, α, k ← 0
Répéter pour k = 1, 2, 3, … jusqu'à convergence :
    1. générer |D| trajectoires τ^(i) avec π_{θ_k}, jusqu'à terminaison
    2. ∇J(θ_k) ≈ (1/|D|) · Σ_i ∇ log π_{θ_k}(τ^(i)) · G(τ^(i))
    3. θ_{k+1} ← θ_k + α · ∇J(θ_k)
```

| Avantages | Inconvénients |
|---|---|
| Actions **discrètes et continues** | Hors ligne **et** sur politique : peu efficace si générer des trajectoires est lent |
| **N'utilise pas la propriété de Markov** : fonctionne sur des MDP partiellement observés (POMDP) sans modification | **Forte variance**, donc mauvaise performance |
| Agnostique à la dynamique : **sans modèle** | Il faut une technique de **réduction de variance** (*reward-to-go*, *baseline*…) |
| **Non biaisé** | |

---

## 4. REINFORCE avec *reward-to-go*

**Problème :** REINFORCE a trop de variance.

**Solution :** le **principe de causalité** : « le futur n'affecte pas le passé ». L'action au temps $t$ ne peut pas influencer les récompenses **passées**. On ne multiplie donc chaque $\nabla\log\pi$ que par les récompenses **à venir**.

```math
\begin{aligned}
\nabla_\theta J(\theta)&\approx\frac1N\sum_{i=1}^{N}\Bigl(\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(\mathbf{a}_t^{(i)}\mid\mathbf{s}_t^{(i)})\Bigr)\Bigl(\sum_{t=1}^{T}r_t^{(i)}\Bigr)\\
&=\frac1N\sum_{i=1}^{N}\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(\mathbf{a}_t^{(i)}\mid\mathbf{s}_t^{(i)})\sum_{t'=1}^{T}r_{t'}^{(i)}\\
&\to\frac1N\sum_{i=1}^{N}\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(\mathbf{a}_t^{(i)}\mid\mathbf{s}_t^{(i)})\underbrace{\sum_{t'=t}^{T}r_{t'}^{(i)}}_{\widehat Q_t(\tau^{(i)})}
\end{aligned}
```

**Note :** les diapositives écrivent un signe « $\geq$ » à la deuxième étape (changement de l'indice de départ $t'=1\to t'=t$). Il vaut mieux lire « ≈ » ici : retirer les récompenses passées ne change pas l'espérance du gradient (le terme retiré a une espérance nulle), mais **diminue la variance**.

**Pourquoi ça marche :** retirer les récompenses passées rend la somme **plus petite**, donc la variance $\mathbb{V}=\mathbb{E}[(X-\mathbb{E}[X])^2]$ **diminue**.

**Le *reward-to-go*** est l'estimé de Monte-Carlo du retour $G_t(\tau)$ :

```math
G_t(\tau)=\sum_{t'=t}^{T}r(\mathbf{s}_{t'},\mathbf{a}_{t'})\approx\sum_{t'=t}^{T}r_{t'}^{(i)}=\widehat Q_t(\tau^{(i)})
```

```text
Même boucle que REINFORCE, avec l'étape 2 :
    ∇J(θ_k) ≈ (1/|D|) · Σ_i Σ_t ∇ log π_{θ_k}(a_t^(i) | s_t^(i)) · ( Σ_{t'=t}^{T} r_{t'}^(i) )
```

**Avantage :** simple à implémenter.

---

## 5. Advantage Actor-Critic (A2C)

### 5.1 Pourquoi aller plus loin

Avec *reward-to-go*, on a encore deux problèmes :

1. $\widehat Q_t(\tau^{(i)})$ est l'estimé d'une espérance à partir d'**un seul échantillon** : variance élevée.
2. Il ne tient compte que d'**un seul futur possible** : une vue très étroite.

### 5.2 L'avantage

On remplace $\widehat Q_t(\tau^{(i)})$ par l'**avantage** :

```math
A^\pi(\mathbf{s}_t,\mathbf{a}_t)=Q^\pi(\mathbf{s}_t,\mathbf{a}_t)-V^\pi(\mathbf{s}_t)
\approx r_t^{(i)}+V^\pi(\mathbf{s}_{t+1})-V^\pi(\mathbf{s}_t)
```

L'approximation de droite est un compromis : elle n'utilise qu'**un seul échantillon de récompense**. (La source écrit $r_t^{(i)}$. Dans la notation du chapitre 1, la récompense reçue après l'action $\mathbf{a}_t$ est $r_{t+1}$. Le schéma de l'algorithme utilise bien $r_{t+1}$.)

L'avantage répond à la question : **« à quel point l'action $\mathbf{a}_t$ est-elle meilleure que la moyenne des actions possibles dans cet état ? »**

**Remarque :** la justification théorique complète de l'avantage est plus riche. Elle passe par le concept de ***baseline***. Pour aller plus loin, la source renvoie à : Sutton et Barto, chapitre 13.4 (*REINFORCE with Baseline*); la thèse de John Schulman; le cours CS 294-112 de Sergey Levine (leçons 5 et 6).

### 5.3 L'acteur et le critique

Caractéristiques : apprentissage **sur politique** et **en ligne** (il existe aussi une version hors ligne). On apprend **deux réseaux** :

- l'**acteur** $\hat\pi_\theta(\mathbf{a}\mid\mathbf{s})$ : prend les **décisions** dans l'environnement;
- le **critique** $\widehat V^\pi_\phi(\mathbf{s})$ : **évalue** si l'acteur fait du bon travail.

![Schéma de l'acteur-critique avec avantage](../assets/rl/04-policy-gradients/actor-critic.svg)

**Étapes :**

1. Entraîner le critique $\widehat V^\pi_\phi(\mathbf{s}_t)$ par MSE avec la cible d'amorçage (*bootstrap target*) $y_k=r_{t+1}+\widehat V^\pi_\phi(\mathbf{s}_{t+1})$. (On peut aussi utiliser une cible Monte-Carlo : $y_k=\widehat Q_t^{(i)}$.)
2. Calculer l'avantage :

```math
\widehat A^\pi\bigl(\mathbf{s}_t,r_{t+1},\mathbf{s}_{t+1}\bigr)=r_{t+1}+\widehat V^\pi_\phi(\mathbf{s}_{t+1})-\widehat V^\pi_\phi(\mathbf{s}_t)
```

3. Résoudre l'objectif de l'acteur :

```math
\nabla_{\theta_k}J(\theta_k)\approx\nabla_{\theta_k}\log\pi_{\theta_k}(\mathbf{a}_t\mid\mathbf{s}_t)\,\widehat A^\pi\bigl(\mathbf{s}_t,r_{t+1},\mathbf{s}_{t+1}\bigr)
```

4. Mettre à jour l'acteur par montée de gradient : $\theta_{k+1}\leftarrow\theta_k+\alpha\nabla_{\theta_k}J(\theta_k)$.

```text
Soit l'acteur π̂_θ(a|s), le critique V̂_φ(s), α, k ← 0
Répéter jusqu'à convergence, pour chaque pas t :
    1. exécuter a_t ~ π_θ(·|s_t) ; observer r_{t+1}, s_{t+1}
    2. mettre à jour V̂_φ(s_t) par MSE avec la cible y = r_{t+1} + V̂_φ(s_{t+1})
    3. ∇J(θ_k) ≈ ∇ log π_{θ_k}(a_t|s_t) · ( r_{t+1} + V̂_φ(s_{t+1}) − V̂_φ(s_t) )
    4. θ_{k+1} ← θ_k + α · ∇J(θ_k)
    5. s_t ← s_{t+1} ;  k ← k + 1
```

**Note :** la source écrit « $a_t\sim\mu(\cdot\mid s_t)$ » à l'étape 1. Pour un algorithme sur politique, l'action est tirée de **la politique courante** de l'acteur. Ce résumé l'écrit ainsi.

| Avantage | Inconvénient |
|---|---|
| **Moins de variance** que REINFORCE avec *reward-to-go* | **Plus** non biaisé : le critique introduit un biais |

---

## 6. Comparaison des trois algorithmes

| | REINFORCE | REINFORCE + *reward-to-go* | Actor-Critic avec avantage |
|---|---|---|---|
| Poids du gradient | $G(\tau)$ | $\widehat Q_t(\tau)=\sum_{t'\ge t}r_{t'}$ | $r_{t+1}+\widehat V(\mathbf{s}_{t+1})-\widehat V(\mathbf{s}_t)$ |
| Réseaux | politique | politique | politique **+** valeur |
| Apprentissage | Hors ligne, sur politique | Hors ligne, sur politique | **En ligne**, sur politique |
| Biais | Non biaisé | Non biaisé | **Biaisé** (critique) |
| Variance | **Forte** | Réduite | **La plus faible** |

---

## 7. À retenir

- Les méthodes par recherche de politique optimisent **directement** $\pi_\theta$ en maximisant $J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[G(\tau)]$.
- Le **théorème du gradient de politique** donne $\nabla_\theta J=\mathbb{E}\bigl[\sum_t\nabla_\theta\log\pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)\,G(\tau)\bigr]$, **sans modèle**.
- **REINFORCE** est non biaisé mais très bruyant. On réduit la variance avec le ***reward-to-go*** (causalité), puis avec une ***baseline*** ou un **critique** (avantage).
- **Actor-Critic** combine l'acteur (politique) et le critique (valeur). Il échange un peu de biais contre beaucoup moins de variance.
- La suite : [05-practical-considerations.md](05-practical-considerations.md) (conseils pratiques pour entraîner ces agents).
