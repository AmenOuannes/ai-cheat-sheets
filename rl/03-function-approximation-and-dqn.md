# Apprentissage par renforcement : approximation de fonction et DQN

> Résumé du module « Apprentissage par renforcement appliqué — Méthodes approximatives et DRL » (rév. 3.6) de Brahim Chaib-draa, synthèse et diapositives de Luc Coupal, GLO-7050, Université Laval. Voir [sources.md](sources.md).
>
> Ce chapitre couvre les méthodes **basées sur les valeurs**. Les méthodes par recherche de politique sont dans [04-policy-gradients.md](04-policy-gradients.md).
> Prérequis : [02-tabular-algorithms.md](02-tabular-algorithms.md).

## 1. Concepts clés (suite)

### 1.1 Méthodes basées sur les valeurs ou par recherche de politique

| Famille | Ce que l'algorithme apprend |
|---|---|
| **Basée sur les valeurs** (*value-based*) | $V^\pi$ et/ou $Q^\pi$. La politique $\pi^\star$ en est **déduite** par inférence. |
| **Par recherche de politique** (*policy search*) | **Directement** $\pi^\star$. |

### 1.2 Hors politique ou sur politique

| | Hypothèse sur les échantillons | Conséquence |
|---|---|---|
| **Sur politique** (*on-policy*) | Ils viennent tous de la **même distribution** (la politique courante). | Si la politique change, même un peu, il faut de **nouveaux échantillons**. |
| **Hors politique** (*off-policy*) | Aucune hypothèse sur leur origine. | On peut réutiliser de vieux échantillons, venus d'une autre politique. |

**Analogies de la source :**

- Sur politique : on doit réapprendre à conduire de zéro à chaque changement de pneus.
- Hors politique : l'expérience des autos tamponneuses et des tracteurs aide à piloter une Formule 1.

Du point de vue d'un algorithme hors politique, les échantillons **ne sont pas liés à la politique apprise**.

### 1.3 Méthodes tabulaires ou approximatives

| | Tabulaires | Approximatives |
|---|---|---|
| Principe | Garder en mémoire **toutes** les valeurs, pour tout l'espace d'états | **Généraliser** à partir de l'expérience avec un approximateur de fonction |
| Exemple | Table $Q^\pi(\mathbf{s},\mathbf{a})$ | $Q^\pi(\mathbf{s},\mathbf{a})\approx\widehat Q^\pi_\theta(\mathbf{s},\mathbf{a})$ |

**Problèmes des méthodes tabulaires :**

1. Elles supposent qu'on peut **parcourir tout l'espace** pendant l'apprentissage. Plus l'espace est grand, plus l'apprentissage est lent, jusqu'à devenir intractable.
2. Elles exigent de **garder tout l'espace en mémoire**.

**Solution :** apprendre un approximateur à partir d'un **petit sous-ensemble** de l'espace, pour **généraliser** à des situations jamais vues.

**Inconvénient :** les garanties théoriques des méthodes tabulaires **ne se transfèrent pas** forcément aux méthodes avec approximateur.

**Remarque :** le RL profond n'est **pas** la seule méthode approximative. D'autres approximateurs peuvent donner de meilleurs résultats dans certains cas : arbres de décision, $k$ plus proches voisins, combinaison linéaire de fonctions caractéristiques (*features*).

---

## 2. Apprentissage par renforcement profond (DRL)

Le DRL utilise des **réseaux de neurones** pour représenter une ou plusieurs de ces fonctions :

- la fonction de valeur $V^\pi$ ou $Q^\pi$ : $\widehat Q^\pi_\theta(\mathbf{s},\mathbf{a})$, $\widehat V^\pi_\theta(\mathbf{s})$;
- la politique : $\widehat\pi_\theta(\mathbf{a}\mid\mathbf{s})$;
- le modèle : $\widehat p_\theta(r,\mathbf{s}'\mid\mathbf{s},\mathbf{a})$.

L'objectif est optimisé par **descente de gradient stochastique** (SGD).

| Avantages | Inconvénients |
|---|---|
| Fonctionne sur de **très grands** espaces | Perd **la plupart des garanties** théoriques du cas tabulaire |
| Gère des situations inconnues (en principe) | **Données corrélées** : l'hypothèse i.i.d. des réseaux profonds est violée |
| Pas de *features* à concevoir (*end-to-end*) | |

**Problème central :** les données séquentielles sont **corrélées** et **non i.i.d.**, alors que les réseaux profonds supposent des données i.i.d. Les techniques ci-dessous (*replay buffer*, réseau cible) réconcilient les deux.

---

## 3. Q-learning approximatif

### 3.1 Rappel : l'astuce du max

On évite de représenter $\pi$ explicitement :

```math
\max_{\mathbf{a}\in\mathcal{A}(\mathbf{s})}Q^\pi(\mathbf{s},\mathbf{a})
\iff
Q^\pi\bigl(\mathbf{s},\pi_{\text{greedy}}(\mathbf{s})\bigr),
\qquad
\pi_{\text{greedy}}(\mathbf{s}):=\arg\max_{\mathbf{a}}Q(\mathbf{s},\mathbf{a})
```

### 3.2 Idée

On remplace la table par un approximateur de paramètres $\theta$ :

```math
\widehat Q^\pi_\theta(\mathbf{s}_t,\mathbf{a}_t)=\theta_1f_1(\mathbf{s}_t,\mathbf{a}_t)+\cdots+\theta_nf_n(\mathbf{s}_t,\mathbf{a}_t)
\quad\text{ou un réseau de neurones}
```

L'apprentissage est **en ligne** et **hors politique** (comme le Q-learning tabulaire).

**Étapes :**

1. Représenter $Q^\pi(\mathbf{s},\mathbf{a})\approx\widehat Q^\pi_\theta(\mathbf{s},\mathbf{a})$.
2. Définir une perte par **erreur quadratique moyenne** (MSE) :

```math
L_k(\theta_k)=\mathbb{E}_{\mathbf{s}'\sim p(\cdot\mid\mathbf{s},\mathbf{a})}\Bigl[\bigl(y-\widehat Q^\pi_\theta(\mathbf{s},\mathbf{a})\bigr)^2\Bigr]_{\theta=\theta_k},
\qquad
y=r(\mathbf{s},\mathbf{a},\mathbf{s}')+\gamma\max_{\mathbf{a}'}\widehat Q^\pi_\theta(\mathbf{s}',\mathbf{a}')
```

Son gradient est :

```math
\tfrac12\nabla_{\theta_k}L(\theta_k)=\mathbb{E}\Bigl[\bigl(r+\gamma\max_{\mathbf{a}'}\widehat Q^\pi_\theta(\mathbf{s}',\mathbf{a}')-\widehat Q^\pi_\theta(\mathbf{s},\mathbf{a})\bigr)\,\nabla_{\theta_k}\widehat Q^\pi_\theta(\mathbf{s},\mathbf{a})\Bigr]_{\theta=\theta_k}
```

3. Optimiser par SGD : $\theta_{k+1}\leftarrow\theta_k-\alpha\nabla_{\theta_k}L(\theta_k)$.

```text
Soit µ(·|s) la politique d'exploration, π = π_greedy, α, k ← 0, et Q̂_θ
Pour chaque pas t de chaque trajectoire :
    1. exécuter a_t ~ µ(·|s_t) ; observer r_{t+1}, s_{t+1}
    2. y = r_{t+1} + γ · max_{a'} Q̂_θ(s_{t+1}, a')
    3. θ ← θ + α · (y − Q̂_θ(s_t, a_t)) · ∇_θ Q̂_θ(s_t, a_t)
    4. s_t ← s_{t+1} ;  k ← k + 1
```

| Avantage | Inconvénient |
|---|---|
| Fonctionne bien avec un approximateur **linéaire** | **Oscille ou diverge** avec un réseau de neurones |

---

## 4. Deep Q-Network (DQN)

### 4.1 Pourquoi le Q-learning avec réseau est instable

**Cause 1 : données séquentielles.** Les échantillons d'une trajectoire sont corrélés et non i.i.d. L'algorithme *surapprend* des sous-séquences.

**Solution : *replay buffer*.** On stocke les transitions $(\mathbf{s},\mathbf{a},r,\mathbf{s}')$ dans une mémoire $\mathcal{D}$. On apprend sur des transitions **tirées au hasard**. L'ordre est mélangé, donc la corrélation est brisée. On peut le faire parce que le Q-learning est **hors politique**. Cette technique s'appelle *experience replay*.

**Cause 2 : cible TD mouvante.** La cible TD

```math
r(\mathbf{s},\mathbf{a},\mathbf{s}')+\gamma\max_{\mathbf{a}'}\widehat Q^\pi_\theta(\mathbf{s}',\mathbf{a}')
```

est **non stationnaire** (contrairement à l'apprentissage supervisé) et **corrélée** à l'approximateur qu'on apprend. Conséquence : $\widehat Q^\pi_\theta$ change lentement, mais $\pi$ peut changer **brusquement**.

**Solution : réseau cible (*target network*).** On gèle périodiquement une copie du réseau, utilisée pour calculer la cible. Tous les $N$ pas : $\widehat Q^\pi_{\theta_{\text{target}}}\leftarrow\widehat Q^\pi_\theta$. Cela réduit les oscillations et la corrélation entre la cible et l'estimateur.

### 4.2 L'algorithme

Les idées clés sont :

1. un **réseau Q** $\widehat Q^\pi_\theta$ (paramètres $\theta$);
2. un **réseau cible** $\widehat Q^\pi_{\theta_{\text{target}}}$, cloné périodiquement du réseau Q;
3. un ***replay buffer*** $\mathcal{D}$;
4. une perte MSE sur des transitions tirées uniformément dans $\mathcal{D}$ :

```math
L_k(\theta_k)=\mathbb{E}_{(\mathbf{s},\mathbf{a},r,\mathbf{s}')\sim\mathcal{U}(\mathcal{D})}\Bigl[\bigl(y-\widehat Q^\pi_\theta(\mathbf{s},\mathbf{a})\bigr)^2\Bigr]_{\theta=\theta_k},
\qquad
y=r+\gamma\max_{\mathbf{a}'}\widehat Q^\pi_{\theta_{\text{target}}}(\mathbf{s}',\mathbf{a}')
```

5. une optimisation par SGD.

```text
Init : buffer D, réseau Q (θ), réseau cible (θ_target ← θ), politique d'exploration µ, α, k ← 0
Pour chaque pas t de chaque trajectoire :
    1. exécuter a_t ~ µ(·|s_t) ; observer r_{t+1}, s_{t+1}
    2. D ← D ∪ {(s_t, a_t, r_{t+1}, s_{t+1})}
    3. tirer un mini-lot de transitions (s, a, r, s') de D
    4. y = r + γ · max_{a'} Q̂_{θ_target}(s', a')
    5. θ ← θ + α · Σ_lot (y − Q̂_θ(s, a)) · ∇_θ Q̂_θ(s, a)
    6. s_t ← s_{t+1} ;  k ← k + 1
    7. si t est un multiple de N : θ_target ← θ
```

![Flux de données de DQN](../assets/rl/03-function-approximation-and-dqn/dqn-architecture.svg)

**Note :** la source écrit $\max_{\mathbf{a}'\in\mathcal{A}(\mathbf{s}_t)}$ à l'étape 4. Ce résumé écrit $\mathcal{A}(\mathbf{s}')$, car on maximise sur les actions de l'**état suivant**.

| Avantages | Inconvénients |
|---|---|
| Excelle dans les jeux **réactifs** (versions récentes meilleures en planification) | Peut être **très long** avant de montrer des progrès |
| **Efficace** en échantillons (réutilisation par le *replay*) | **Difficile à stabiliser** |
| | Ne fonctionne pas, dans sa forme classique, sur les **actions continues** |

**Améliorations liées à DQN :**

- Double DQN (voir section 5);
- Dueling DQN;
- Q-learning avec retours à $N$ pas (*N-step returns*);
- *Prioritized experience replay*;
- pour les **actions continues** : Deep Deterministic Policy Gradient (DDPG). C'est un mélange de méthode basée sur les valeurs et de recherche de politique. Un second réseau représente la politique $\mu_\phi(\mathbf{s})\approx\arg\max_{\mathbf{a}}Q^\pi_\theta(\mathbf{s},\mathbf{a})$.

---

## 5. Double Deep Q-Network (DDQN)

### 5.1 Biais de maximisation

**Problème :** la cible TD de DQN est **trop optimiste**.

**Cause :** DQN prend un **maximum sur un approximateur imparfait et bruité** (surtout au début de l'entraînement).

**Exemple de la source :** si la vraie fonction vaut $Q(\mathbf{s},\mathbf{a})=0$ partout, et si l'estimateur est $\widehat Q^\pi(\mathbf{s},\mathbf{a})\in[-1,1]$, alors le maximum de la vraie valeur est $0$, mais le maximum de l'estimateur est **biaisé positivement**.

### 5.2 Solution

Utiliser un réseau **différent** pour **choisir** l'action et pour **évaluer** sa valeur dans la cible :

```math
y=r(\mathbf{s},\mathbf{a},\mathbf{s}')+\gamma\,\widehat Q^\pi_{\theta_{\text{target}}}\Bigl(\mathbf{s}',\ \arg\max_{\mathbf{a}'\in\mathcal{A}(\mathbf{s}')}\widehat Q^\pi_\theta(\mathbf{s}',\mathbf{a}')\Bigr)
```

- Le réseau **en ligne** $\widehat Q^\pi_\theta$ **choisit** l'action ($\arg\max$).
- Le réseau **cible** $\widehat Q^\pi_{\theta_{\text{target}}}$ **évalue** cette action.

| DQN | Double DQN |
|---|---|
| $y=r+\gamma\max_{\mathbf{a}'}Q_{\text{target}}(\mathbf{s}',\mathbf{a}')$ | $y=r+\gamma\,Q_{\text{target}}\bigl(\mathbf{s}',\arg\max_{\mathbf{a}'}Q_\theta(\mathbf{s}',\mathbf{a}')\bigr)$ |
| Sélection **et** évaluation par le même réseau | Sélection et évaluation **séparées** |

![Cible de DQN et cible de Double DQN](../assets/rl/03-function-approximation-and-dqn/dqn-vs-double-dqn.svg)

**Avantages :** amélioration efficace, simple à implémenter, sans effet négatif signalé.

---

## 6. À retenir

- **Tabulaire** : une case par état-action. **Approximatif** : on généralise avec $\theta$.
- Le DRL viole l'hypothèse i.i.d. Le *replay buffer* mélange les transitions. Le **réseau cible** stabilise la cible.
- **DQN** = Q-learning + réseau profond + *replay buffer* + réseau cible. Il est hors politique, et limité aux actions discrètes.
- **Double DQN** corrige le biais de maximisation en séparant sélection et évaluation.
- Pour les actions continues, voir DDPG ou les méthodes par politique, dans [04-policy-gradients.md](04-policy-gradients.md).
