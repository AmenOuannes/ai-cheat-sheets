# Apprentissage par renforcement : algorithmes fondamentaux (tabulaires)

> Résumé du module « Apprentissage par renforcement appliqué — Algorithmes fondamentaux » (rév. 4.0) de Brahim Chaib-draa, synthèse et diapositives de Luc Coupal, GLO-7050, Université Laval. Voir [sources.md](sources.md).
>
> Prérequis : [01-foundations.md](01-foundations.md) (MDP, $V^\pi$, $Q^\pi$, équations de Bellman).

## 1. Concepts clés

### 1.1 Haut niveau

| Opposition | Définition |
|---|---|
| **Sans modèle** (*model-free*) | L'agent n'a pas besoin d'un modèle. Il apprend par essai et erreur. |
| **Basé sur un modèle** (*model-based*) | L'agent apprend un modèle de zéro, ou l'améliore par l'expérience, ou le connaît à l'avance. |
| **Apprentissage** (*learning*) | Acquérir des habiletés ou des connaissances : essai et erreur, imitation ou supervision d'un professeur (ex. : *curriculum learning*). |
| **Planification** (*planning*) | Déterminer les étapes pour atteindre un but. **Prérequis : un modèle** de l'environnement (calendrier, carte, règles de la physique ou d'un jeu). |

### 1.2 Bas niveau

- **Prédiction :** à partir de mes connaissances actuelles, que puis-je déduire du futur ? Exemple : estimer $Q^\pi$ ou $V^\pi$. Cela implique de l'incertitude.
- **Contrôle :** choisir une stratégie **optimale** pour atteindre un but. Exemple : estimer $V^\star$, $Q^\star$ ou $\pi^\star$.
- **Apprentissage en ligne** (*on-line*) : l'agent apprend au fur et à mesure qu'il agit. Exemple : TD-learning.
- **Apprentissage hors ligne** (*off-line*) : l'apprentissage est retardé jusqu'à la collecte de $m$ trajectoires (*batch size*). Exemple : *Batch RL*.

---

## 2. Paysage algorithmique

### 2.1 Taxonomie

```text
Programmation dynamique (modèle connu et parfait)
└── PD exacte : évaluation de politique, amélioration de politique,
    itération de valeur, itération de Q-valeur, itération de politique
    PD asynchrone, PD approximative

Apprentissage par renforcement [profond]
├── Sans modèle
│   ├── Basé sur les valeurs : Monte Carlo Control, Q-learning, TD(λ),
│   │   [Double, Dueling] DQN, C51
│   └── Par recherche de politique : méthodes sans gradient, Policy Gradient
│       (REINFORCE), Actor-Critic (A2C, A3C, ACER), TRPO, PPO
│       → combinaisons : DPG/DDPG, TD3, Maximum Entropy DRL (Soft Q-learning, Soft Actor-Critic)
└── Avec modèle
    ├── Modèle connu, sans solution analytique : Monte Carlo Tree Search, ExIt, AlphaGo, AlphaZero
    └── Modèle appris : iLQR, GPs, STEVE, SOLAR, Dyna-Q, Priority Sweeping, PILCO, E2C

RL/DRL avancé : distribué, méta-RL, hiérarchique, par transfert, entropie maximale,
inverse, distributionnel, conception de récompense, continu, multi-agent
```

Ce chapitre couvre quatre algorithmes : **itération de Q-valeur**, **itération de politique**, **Monte-Carlo avec départ exploratoire** et **Q-learning tabulaire**. Les méthodes avec approximation et par recherche de politique sont dans [03-function-approximation-and-dqn.md](03-function-approximation-and-dqn.md) et [04-policy-gradients.md](04-policy-gradients.md).

### 2.2 Pourquoi autant d'algorithmes ?

- **Compromis différents.** Si le calcul est limité mais que générer des trajectoires est très rapide, Monte-Carlo est plus efficace que la différence temporelle.
- **Hypothèses différentes.** Avec un modèle parfait, on peut utiliser la programmation dynamique.
- **Contraintes différentes.** Avec des actions continues, on ne peut pas utiliser la famille Q-learning.

### 2.3 Trois façons de mettre à jour une valeur

**Notation :** $\mathbf{s}_t^{(k)}$ désigne un **échantillon**. $\mathbf{s}_t$ désigne autre chose (choisi au hasard, résultat d'un calcul).

**Opération de mise à jour** (*backup operation*) : on remplace une V-valeur ou une Q-valeur par une estimation de son successeur possible. Un **balayage** (*sweep*) applique cette opération à chaque valeur de l'espace.

| Famille | Ce qu'elle utilise pour estimer | Mise à jour |
|---|---|---|
| **Programmation dynamique** | Espérance mathématique, **modèle**, estimation courante | $Q_{i+1}(\mathbf{s},\mathbf{a})\leftarrow\mathbb{E}_{\mathbf{s}'\sim p}\bigl[r(\mathbf{s},\mathbf{a},\mathbf{s}')+\gamma\max_{\mathbf{a}'}Q_i(\mathbf{s}',\mathbf{a}')\bigr]$ |
| **Monte-Carlo** | Moyenne empirique de trajectoires **complètes** | $Q_{k+1}(\mathbf{s}_t,\mathbf{a}_t)\leftarrow Q_k(\mathbf{s}_t,\mathbf{a}_t)+\tfrac1k\bigl[G_t^{(k)}(\tau)-Q_k(\mathbf{s}_t,\mathbf{a}_t)\bigr]$ |
| **Différence temporelle** | Échantillon **partiel** + estimation courante du reste | $Q_{k+1}(\mathbf{s}_t,\mathbf{a}_t)\leftarrow Q_k(\mathbf{s}_t,\mathbf{a}_t)+\alpha\bigl[r_{t+1}^{(k)}+\gamma\max_{\mathbf{a}'}Q_k(\mathbf{s}_{t+1}^{(k)},\mathbf{a}')-Q_k(\mathbf{s}_t,\mathbf{a}_t)\bigr]$ |

**Diagrammes de mise à jour** (*backup diagrams*) de la source :

- **PD :** l'arbre complet est parcouru sur un niveau. Chaque état suivant $\mathbf{s}'$ et chaque action suivante $\mathbf{a}'$ sont pondérés ou maximisés.
- **Monte-Carlo :** une **seule branche** va jusqu'à l'état terminal.
- **TD (Q-learning) :** un **seul pas** est échantillonné. Le reste est remplacé par l'estimation $\max_{\mathbf{a}'}Q_k$.

![Diagrammes de mise à jour : PD, Monte-Carlo et TD](../assets/rl/02-tabular-algorithms/backup-diagrams-dp-mc-td.svg)

---

## 3. Modèle connu et parfait : programmation dynamique exacte

> « Après avoir lu un livre sur les cubes Rubik, on sait résoudre tous les cubes Rubik… juste en réfléchissant. »

**Caractéristiques :**

- Résolution par **planification**. Elle exige un modèle de l'environnement.
- Algorithme **hors ligne**, **sans phase d'apprentissage**. L'agent n'interagit pas avec l'environnement.

**Idées clés :**

1. Décomposer le problème en sous-problèmes plus simples.
2. Trouver la solution optimale de chaque sous-problème.
3. Résoudre récursivement avec ces solutions.

| Avantage | Inconvénients |
|---|---|
| **Garantit** une solution optimale exacte | Il faut le modèle, supposé **parfait** |
| | **Malédiction de la dimensionnalité** : mémoire et calcul augmentent avec l'espace états-actions |

**Pourquoi l'étudier ?** Toutes les méthodes de RL visent des résultats semblables, mais en se libérant des contraintes de la PD (au prix parfois de l'optimalité garantie). La PD donne les bases pour comprendre les mécanismes du RL.

### 3.1 Itération de Q-valeur

> « Penser à tous les scénarios possibles… obsessivement, sans rien laisser de côté. »

**Idées clés :**

1. Estimer et **stocker** la Q-valeur de **chaque couple état-action**.
2. Répéter en améliorant l'estimation jusqu'à la convergence : $Q_i^\pi\xrightarrow{i\to\infty}Q^\star$.

**Mise à jour (version synchrone) :**

```math
Q^\pi_{i+1}(\mathbf{s},\mathbf{a})\leftarrow\sum_{\mathbf{s}'}p(\mathbf{s}'\mid\mathbf{s},\mathbf{a})\Bigl[r(\mathbf{s},\mathbf{a},\mathbf{s}')+\gamma\max_{\mathbf{a}'\in\mathcal{A}(\mathbf{s}')}Q^\pi_i(\mathbf{s}',\mathbf{a}')\Bigr]
\qquad\forall\,\mathbf{s}\in\mathcal{S},\ \mathbf{a}\in\mathcal{A}(\mathbf{s})
```

| Avantages | Inconvénients |
|---|---|
| Intuitif, rapide à implémenter | Mémoire de la Q-table : $2\cdot\lvert\mathcal{S}\times\mathcal{A}\rvert$ (version synchrone : ancienne et nouvelle table) |
| Convergence garantie | Limité aux espaces états-actions de taille modeste |

**En pratique :** on arrête avant l'infini, avec un seuil d'erreur $\epsilon$. L'algorithme converge alors **approximativement** : $Q^\pi\overset{\approx}{\to}Q^\star$ et $\pi\approx\pi^\star$.

```text
Init: Q-table[s, a] ← 0  pour tout s ∈ S, a ∈ A(s)
Init: seuil ε > 0                                   # critère d'arrêt
répéter                                             # un « sweep »
    Δ ← 0 ;  Q_old ← Q-table
    pour tout s ∈ S et a ∈ A(s) :
        Q-table[s, a] ← Σ_{s'} p(s'|s, a) [ r(s, a, s') + γ max_{a'} Q_old[s', a'] ]
        Δ ← max(Δ, |Q_old[s, a] − Q-table[s, a]|)
jusqu'à Δ < ε
Sortie : π*(s) ≈ argmax_{a ∈ A(s)} Q-table[s, a]    # politique déterministe
```

### 3.2 Itération de politique

> « Penser librement, voir où ça mène… explorer jusqu'à tout avoir vu. »

**Idées clés :**

1. À chaque balayage, **fixer la politique** (une action par état).
2. Estimer et stocker la **V-valeur de chaque état**.
3. Choisir une meilleure politique par un regard d'**un pas en avant** (*one-step look-ahead*).
4. Répéter : $V^\pi_k\to V^\star$ et $\pi_k\to\pi^\star$.

**Algorithme :** on part d'une politique arbitraire $\pi_0$, puis on répète deux étapes.

1. **Évaluer** la politique courante (répéter jusqu'à convergence vers $V^\pi$) :

```math
V^\pi_{i+1}(\mathbf{s})\leftarrow\sum_{\mathbf{s}'}p\bigl(\mathbf{s}'\mid\mathbf{s},\pi_k(\mathbf{s})\bigr)\Bigl[r\bigl(\mathbf{s},\pi_k(\mathbf{s}),\mathbf{s}'\bigr)+\gamma V^\pi_i(\mathbf{s}')\Bigr]
\qquad\forall\,\mathbf{s}\in\mathcal{S}
```

2. **Améliorer** la politique :

```math
\pi_{k+1}(\mathbf{s})\leftarrow\arg\max_{\mathbf{a}\in\mathcal{A}(\mathbf{s})}\sum_{\mathbf{s}'}p(\mathbf{s}'\mid\mathbf{s},\mathbf{a})\Bigl[r(\mathbf{s},\mathbf{a},\mathbf{s}')+\gamma V^\pi(\mathbf{s}')\Bigr]
```

| Avantages | Inconvénients |
|---|---|
| Intuitif, rapide à implémenter | Mémoire de la V-table et de la π-table : $3\cdot\lvert\mathcal{S}\rvert$ |
| Convergence garantie, et plus rapide que l'itération de Q-valeur (sous certaines conditions) | Limité aux espaces de taille modeste |

```text
Init: V-table[s] ← 0 ;  π-table[s] ← action arbitraire de A(s)  pour tout s
Init: seuil ε > 0
répéter
    # 1. Évaluation de politique
    répéter
        Δ ← 0 ;  V_old ← V-table
        pour tout s ∈ S :
            V-table[s] ← Σ_{s'} p(s'|s, π-table[s]) [ r(s, π-table[s], s') + γ V_old[s'] ]
            Δ ← max(Δ, |V_old[s] − V-table[s]|)
    jusqu'à Δ < ε
    # 2. Amélioration de politique
    stable ← vrai
    pour tout s ∈ S :
        a_old ← π-table[s]
        π-table[s] ← argmax_a Σ_{s'} p(s'|s, a) [ r(s, a, s') + γ V-table[s'] ]
        si a_old ≠ π-table[s] : stable ← faux
jusqu'à stable
Sortie : π*(s) ≈ π-table[s]
```

**Comparaison :** l'itération de Q-valeur combine évaluation et amélioration dans un seul `max`. L'itération de politique les sépare : évaluation de $V^\pi$ pour une politique fixe, puis amélioration gloutonne.

---

## 4. Modèle inconnu : RL sans modèle

**Problème :** on n'a pas de modèle. $p(\mathbf{s}'\mid\mathbf{s},\mathbf{a})$ et $r(\mathbf{s},\mathbf{a},\mathbf{s}')$ sont inconnus. Il est impossible de calculer à l'avance une solution optimale **exacte**.

**Solution :** interagir avec l'environnement (réel ou simulé) pour **apprendre** $V^\pi$, $Q^\pi$ et $\pi$.

D'un point de vue appliqué, la garantie d'optimalité et l'exactitude ne sont pas toujours nécessaires. Exemple de la source : concevoir une fusée autonome qui atterrit sur une planète mal connue.

### 4.1 Méthodes Monte-Carlo (MC)

> « Essayer plusieurs fois, apprendre de ses erreurs… de temps en temps. »

**Caractéristiques :**

- Interagit avec l'environnement.
- Collecte des trajectoires **complètes**.
- Apprentissage **hors ligne**, **sans modèle**.
- **Pas de *bootstrap*** (contrairement à la PD).
- N'exploite pas la propriété de Markov.

**Idée clé :** remplacer l'espérance des équations de Bellman par une **moyenne empirique** de plusieurs trajectoires. Cela fonctionne grâce à la **loi des grands nombres**.

**Estimé de Monte-Carlo.** Pour $N$ échantillons $x^{(n)}$ tirés de la loi de $X$ :

```math
\mathbb{E}\bigl[g(X)\bigr]=\int_{\mathcal{X}}g(x)f_X(x)\,dx\ \approx\ \frac1N\sum_{n=1}^{N}g\bigl(x^{(n)}\bigr)=\hat g_N
```

(Dans le cas discret, l'intégrale devient $\sum_x g(x)\,\mathbb{P}(X=x)$.)

**Dans le contexte du RL :**

```math
Q^\pi_{k+1}(\mathbf{s}_t,\mathbf{a}_t)\leftarrow\frac1k\sum_{j=1}^{k}G_t^{(j)}(\tau)
```

Ce calcul devient coûteux quand $k$ grandit. **Solution : moyenne incrémentale.**

```math
\begin{aligned}
Q_{k+1}&=\frac1k\sum_{j=1}^{k}G^{(j)}
=\frac1k\Bigl(G^{(k)}+\sum_{j=1}^{k-1}G^{(j)}\Bigr)
=\frac1k\Bigl(G^{(k)}+(k-1)\,Q_k\Bigr)\\
&=\frac1k\Bigl(G^{(k)}+kQ_k-Q_k\Bigr)
=Q_k+\frac1k\bigl[G^{(k)}-Q_k\bigr]
\end{aligned}
```

**Forme générale d'une règle de mise à jour :**

```math
\text{Estimé}_{\text{nouveau}}\leftarrow\text{Estimé}_{\text{ancien}}+\text{Pas}\,\bigl[\underbrace{\text{Cible}-\text{Estimé}_{\text{ancien}}}_{\text{« erreur » de l'estimé}}\bigr]
```

| Avantages | Inconvénients |
|---|---|
| Pas de modèle | Dépend de la capacité à générer **beaucoup** de trajectoires (long, coûteux ou risqué ?) |
| Apprentissage par lots, utile quand le calcul est plus lent que la production de trajectoires | Seulement pour les environnements **épisodiques** (chaque trajectoire doit finir) |
| **Aucun biais** : $G_t$ est un estimateur non biaisé de $V^\pi(\mathbf{s}_t)$ | **Variance élevée** : $G_t$ dépend de beaucoup d'éléments aléatoires (actions, transitions, récompenses) |
| Les estimés par état sont indépendants : on peut échantillonner un sous-ensemble d'états | |

**Enjeu pratique.** La convergence vers $Q^\star$ et $\pi^\star$ est garantie si (1) l'évaluation de politique utilise une infinité d'épisodes, et (2) chaque couple état-action est visité une infinité de fois. En pratique, il faut contourner ces deux hypothèses :

1. relâcher l'exigence d'une infinité de trajectoires;
2. gérer le **dilemme exploration/exploitation**.

### 4.2 Monte-Carlo avec départ exploratoire (*Monte Carlo ES*)

**Idées clés :**

1. C'est la version Monte-Carlo de l'**itération de politique**.
2. On alterne **épisode par épisode** entre évaluation et amélioration.
3. On ne compte que la **première visite** (*first-visit MC*) de chaque couple état-action dans un épisode. Il existe aussi une version *every-visit*.
4. On **choisit au hasard le point de départ** $(\mathbf{s}_0,\mathbf{a}_0)$ de chaque trajectoire. C'est le **départ exploratoire**.

**Avantage :** traite l'exploration grâce au départ exploratoire. Chaque évaluation de politique ne va plus jusqu'au bout : elle déplace seulement un peu $Q_k$ vers $Q^\pi_k$.

**Inconvénient :** la preuve formelle de convergence de Monte Carlo ES est un **problème ouvert**.

```text
Init: Q-table[s, a] ← 0 ;  K-table[s, a] ← 0 ;  π-table[s] ← action arbitraire
répéter
    (s0, a0) ← tirage aléatoire de s ∈ S et a ∈ A(s)
    τ ← trajectoire générée avec π-table à partir de (s0, a0) jusqu'à l'état terminal
    G ← 0
    pour t = T−1, T−2, …, 0 :
        G ← γ·G + r_{t+1}
        si (s_t, a_t) n'apparaît pas dans τ[0 : t−1] :         # première visite
            K-table[s_t, a_t] ← K-table[s_t, a_t] + 1
            Q-table[s_t, a_t] ← Q-table[s_t, a_t] + (1 / K-table[s_t, a_t]) · (G − Q-table[s_t, a_t])
            π-table[s_t] ← argmax_a Q-table[s_t, a]            # amélioration
jusqu'à stabilité de Q et de π
Sortie : π*(s) ≈ π-table[s]
```

**Note :** le pseudocode de la diapositive écrit le terme d'erreur $G_t-\gamma\,Q_{\text{old}}$. La règle incrémentale de la diapositive 55 donne $G_t-Q_{\text{old}}$. Ce résumé utilise la forme dérivée.

### 4.3 Méthodes par différence temporelle (TD)

> « Essayer quelque chose et apprendre de ses erreurs en cours de route. »

**Caractéristiques :**

- Interagit avec l'environnement.
- Collecte des échantillons de trajectoire **partiels**.
- ***Bootstrap***, comme la PD.
- Apprentissage **en ligne**, **sans modèle**.
- Exploite la propriété de Markov.

**Idée clé :** apprendre au fur et à mesure, à partir d'échantillons d'interaction **et** de l'estimation courante.

**Mise à jour en pratique :** on donne plus de poids aux expériences récentes, avec une moyenne pondérée exponentielle. Exemple, l'algorithme **SARSA** :

```math
Q^\pi_{k+1}(\mathbf{s}_t,\mathbf{a}_t)\leftarrow Q^\pi_k(\mathbf{s}_t,\mathbf{a}_t)+\alpha\Bigl[\underbrace{r^{(k)}_{t+1}+\gamma Q^\pi_k(\mathbf{s}^{(k)}_{t+1},\mathbf{a}_{t+1})}_{\text{cible TD}}-Q^\pi_k(\mathbf{s}_t,\mathbf{a}_t)\Bigr]
```

- $\alpha\in\,]0,1]$ est le **taux d'apprentissage** (*learning rate*).
- La quantité entre crochets est l'**erreur TD**.
- Le terme $r^{(k)}_{t+1}$ est un échantillon. $Q^\pi_k$ est une estimation du vrai $Q$.

**Effet de $\alpha$.** En développant la récurrence (avec $\gamma=1$ pour simplifier, comme dans la source), on obtient une moyenne pondérée exponentielle :

```math
Q_{k+1}=(1-\alpha)^k\,Q_1+\sum_{i=1}^{k}\alpha(1-\alpha)^{k-i}\bigl(r^{(i)}+Q'_i\bigr)
```

Ici $Q_1$ est l'estimé initial et $Q'_i=Q_i(\mathbf{s}_{t+1},\mathbf{a}_{t+1})$.

| $\alpha$ | Poids des échantillons (du plus récent au plus ancien) | Interprétation |
|---|---|---|
| $0.1$ | $0.1,\ 0.09,\ 0.081,\ 0.0729,\ 0.0656,\ \ldots$ et $0.59$ pour $Q_1$ | Le passé lointain compte presque autant que le présent |
| $0.95$ | $0.95,\ 0.0475,\ 0.0024,\ 0.0001,\ \ldots$ | Seul l'échantillon récent compte |

| Avantages | Inconvénients |
|---|---|
| Pas de modèle | **Légèrement biaisé** : la cible TD est un estimé biaisé du vrai $Q^\pi$ |
| Apprend au fur et à mesure (utile si les trajectoires sont longues) | Les valeurs d'initialisation influencent le résultat |
| Apprend de trajectoires **incomplètes** | |
| **Faible variance** : la cible dépend d'un seul pas aléatoire | |

### 4.4 Q-learning tabulaire

**Idées clés :**

1. C'est une **approximation stochastique** de l'itération de Q-valeur.
2. L'apprentissage est **hors politique** (*off-policy*) : la politique apprise $\pi$ est indépendante de la politique $\mu$ suivie pour échantillonner.

$Q^\pi_k\xrightarrow{k\to\infty}Q^\star$ et $\pi_k\xrightarrow{k\to\infty}\pi^\star$.

| Avantage | Inconvénient |
|---|---|
| Converge vers $Q^\star$ même si l'agent agit de façon sous-optimale à l'échantillonnage | La convergence exige une **exploration suffisante** de $\mathcal{S}\times\mathcal{A}$. La stratégie d'exploration doit être adaptée à l'environnement. |

**Algorithme.** Soit $\mu(\cdot\mid\mathbf{s}_t)$ une politique exploratoire (aléatoire, gloutonne, $\epsilon$-gloutonne…), $\pi$ la politique cible, $\alpha\in\,]0,1]$ et $k\leftarrow0$. Pour chaque pas de chaque trajectoire :

1. Exécuter $\mathbf{a}_t\sim\mu(\cdot\mid\mathbf{s}_t)$, puis observer $r^{(k)}_{t+1}$ et $\mathbf{s}^{(k)}_{t+1}$.
2. Calculer l'action gloutonne $\pi(\mathbf{s}^{(k)}_{t+1})=\arg\max_{\mathbf{a}'}Q_k(\mathbf{s}^{(k)}_{t+1},\mathbf{a}')$.
3. Mettre à jour :

```math
Q_{k+1}(\mathbf{s}_t,\mathbf{a}_t)\leftarrow Q_k(\mathbf{s}_t,\mathbf{a}_t)+\alpha\Bigl[r^{(k)}_{t+1}+\gamma\max_{\mathbf{a}'\in\mathcal{A}(\mathbf{s}_{t+1})}Q_k(\mathbf{s}^{(k)}_{t+1},\mathbf{a}')-Q_k(\mathbf{s}_t,\mathbf{a}_t)\Bigr]
```

4. $k\leftarrow k+1$.

L'étape 3 remplace l'argmax de l'étape 2 par un `max` : c'est l'**astuce du max**.

**En pratique :** on fait décroître lentement $\alpha$ selon une suite $\{\alpha_k\}$ avec $0<\alpha_{k+1}<\alpha_k\le1$.

**SARSA ou Q-learning ?** SARSA utilise l'action réellement choisie $\mathbf{a}_{t+1}$ dans la cible (la politique évaluée est celle qui agit). Q-learning utilise le `max` (la politique évaluée est gloutonne, indépendante de la politique d'exploration).

---

## 5. Comparaison des méthodes

| | PD (itération de $Q$ / de politique) | Monte-Carlo ES | TD ($Q$-learning) |
|---|---|---|---|
| Modèle requis | **Oui**, parfait | Non | Non |
| Interaction avec l'environnement | Non | Oui | Oui |
| Données | Espérance exacte sur le modèle | Trajectoires **complètes** | Échantillons **partiels** |
| *Bootstrap* | Oui | **Non** | Oui |
| Apprentissage | Hors ligne, sans apprentissage | Hors ligne | **En ligne** |
| Biais / variance | Pas d'échantillonnage | Sans biais, **forte variance** | Léger biais, **faible variance** |
| Environnements | Épisodiques ou non | **Épisodiques** seulement | Épisodiques ou continus |
| Limite principale | Taille de l'espace, modèle parfait | Beaucoup de trajectoires, variance | Biais, exploration, initialisation |

---

## 6. À retenir

- La **PD** résout exactement un MDP quand le modèle est connu. Elle ne passe pas à l'échelle.
- **Monte-Carlo** et **TD** remplacent le modèle par des **échantillons**. MC attend la fin de l'épisode. TD apprend à chaque pas et réutilise ses estimations (*bootstrap*).
- Toutes les méthodes reposent sur la même idée : $\text{estimé}\leftarrow\text{estimé}+\text{pas}\cdot\text{erreur}$.
- Le **Q-learning** est hors politique. Il converge vers $Q^\star$ si l'exploration est suffisante et si $\alpha$ décroît correctement.
- Ces algorithmes sont **tabulaires** : une case par couple état-action. Voir le chapitre suivant pour l'approximation de fonction.
