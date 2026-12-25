# Apprentissage par renforcement : notions fondamentales

> Résumé du module « Apprentissage par renforcement appliqué — Notions fondamentales » (rév. 4.0) de Brahim Chaib-draa, synthèse et diapositives de Luc Coupal, GLO-7050, Université Laval. Voir [sources.md](sources.md).

## 1. Vue d'ensemble

### 1.1 Le paradigme

De façon informelle, l'apprentissage par renforcement (RL) met en jeu trois éléments :

- un **agent** : une entité qui observe, prend des décisions, agit et apprend de ses actions;
- un **environnement** : l'univers de l'agent. Pour chaque action, il renvoie une **rétroaction**, c.-à-d. un signal de **récompense**;
- un **but** : l'état final que l'agent doit atteindre.

**Objectif informel :** l'agent trouve par lui-même la meilleure stratégie (une **politique** optimale) pour atteindre son but, en se basant uniquement sur les récompenses.

### 1.2 RL et autres paradigmes

| Paradigme | Ce qu'on apprend |
|---|---|
| Apprentissage supervisé | Un **modèle**, à partir de données étiquetées |
| Apprentissage non supervisé | Une **structure**, à partir de données non étiquetées |
| Apprentissage par renforcement | À **agir de façon optimale** dans une situation de prise de décision séquentielle (PDS) |

Le RL combine l'apprentissage machine et le problème de **prise de décision séquentielle**.

### 1.3 Ce qui rend le RL différent

- **Pas d'étiquette** : seulement des observations et un signal de récompense.
- Les données sont **séquentielles et ordonnées**. Sauter de l'avion, compter jusqu'à 10, puis mettre son parachute n'est pas la même chose que l'ordre inverse.
- Les récompenses **dépendent des actions** exécutées.
- Les conséquences d'une action ne sont **pas nécessairement immédiates**. Semer des tomates ne donne pas de tomates mûres tout de suite.

**Problème central :** comment savoir si une récompense $r$ est causée par l'action $a$ ?

**Idée clé :** en RL, les données ne sont **pas indépendantes et identiquement distribuées**. C'est l'inverse de l'hypothèse habituelle en apprentissage profond.

### 1.4 RL et autres approches de la PDS

Un **modèle de l'environnement** est la représentation abstraite que l'agent possède du comportement de l'univers. Exemples : les règles de la physique, les règles d'un jeu.

Le RL se distingue dans trois cas :

1. Aucun modèle n'existe. On ne peut recueillir de l'information que **par interaction**.
2. Un modèle existe, mais il est **incomplet ou inexact**.
3. Un modèle existe, mais l'**espace de recherche est intractable**.

Les composantes clés sont l'**échantillonnage et l'optimisation**, et l'utilisation d'**approximateurs de fonction**.

| Situation | Approche |
|---|---|
| Modèle exact disponible **et** solution analytique | Théorie du contrôle, recherche opérationnelle, optimisation combinatoire |
| Pas de modèle, modèle imparfait **ou** espace intractable | Apprentissage par renforcement |

### 1.5 Exemples d'environnements

- **Simulateurs :** simulateur de physique (locomotion), jeux vidéo (Atari avec Gym, StarCraft II avec PySC2).
- **Robotique :** pilotage d'aéronef, bras robotisé, automatisation d'entrepôt.
- **Ressources réelles :** gestion des tâches d'une grappe de calcul, refroidissement d'un centre de données.

**Particularités :**

| Type | Caractéristiques |
|---|---|
| Simulateurs | États et actions discrets ou continus; haute dimension possible; temps réel possible; information imparfaite possible; coopération multi-agent possible |
| Robotique | Actions et observations continues et de haute dimension; temps réel; information imparfaite (capteurs limités et bruités) |
| Communs à tous | **Planification à long terme** (délai entre cause et effet); stratégie d'**exploration/exploitation** |

---

## 2. Formalisme et outils mathématiques

### 2.1 Processus de décision de Markov (MDP)

Un MDP est un formalisme pour étudier la PDS **en contexte d'incertitude**. En RL, on cherche à résoudre un MDP de façon **explicite ou implicite**.

**Propriété de Markov :** « le futur est indépendant du passé étant donné le présent ». L'état présent caractérise entièrement l'environnement. L'historique n'apporte aucune information de plus.

```math
p(\mathbf{s}_{t+1}\mid \mathbf{s}_t,\mathbf{a}_t)
=
p(\mathbf{s}_{t+1}\mid \mathbf{s}_1,\mathbf{a}_1,\ldots,\mathbf{s}_t,\mathbf{a}_t)
```

Un MDP est défini par le tuple $\langle\mathcal{S},\mathcal{A},r,p,\mathbf{s}_0\rangle$ :

- $\mathcal{S}$ : ensemble des **états** valides;
- $\mathcal{A}$ : ensemble des **actions** valides (notation explicite : $\mathcal{A}(\mathbf{s})$);
- $r:\mathcal{S}\times\mathcal{A}\times\mathcal{S}\to\mathbb{R}$ : fonction de **récompense**;
- $p(\mathbf{s}'\mid\mathbf{s},\mathbf{a})$ : **modèle** du système;
- $\mathbf{s}_0$ : **état initial**.

### 2.2 Notation

Il n'existe pas de notation unifiée en RL. La terminologie varie d'un auteur à l'autre. Vérifiez comment l'auteur définit sa notation et portez attention au contexte.

| Typographie | Sens |
|---|---|
| $c$ | scalaire |
| $C$ | vecteur aléatoire |
| $\mathbf{c}$ | réalisation d'un vecteur aléatoire |
| $\mathcal{C}$ | espace de probabilité (valeurs possibles d'une variable aléatoire) |

Termes anglais courants : *time step*, *time horizon*, *state*, *observation*, *action*, *policy*, *trajectory / episode / rollout*, *model / transition function / dynamics*, *reward*, *return*.

### 2.3 Temps et horizon

- Le **temps** $t$ peut être discret ou continu. Il n'est pas forcément temporel (ex. : une machine à états).
- L'**horizon** $T$ est le dernier temps d'une séquence. Il peut être fini ou infini.
- Pour une séquence finie $\mathbf{s}_1,\ldots,\mathbf{s}_T$, l'état $\mathbf{s}_T$ est l'**état terminal**.

### 2.4 Observation et état

| | Contenu | Notation |
|---|---|---|
| **Observation** | Une **partie** de l'information sur l'environnement | $\mathbf{o}_t\in\mathcal{O}$ |
| **État** | La **totalité** de l'information sur l'environnement | $\mathbf{s}_t\in\mathcal{S}$ |

- Si $\mathbf{o}_t=\mathbf{s}_t$ : environnement **complètement observé**.
- Si $\mathbf{o}_t\subset\mathbf{s}_t$ : environnement **partiellement observé**.

**Attention :** la littérature écrit souvent $\mathbf{s}_t$ pour une observation partielle. Vérifiez le contexte.

### 2.5 Action

L'espace d'action $\mathcal{A}$ est l'ensemble des actions valides. Il peut être :

- **discret** : les quatre déplacements de Pac-Man;
- **continu** : les commandes de direction et de profondeur d'un avion.

### 2.6 Politique

Une **politique** $\pi$ indique quelle action prendre selon le contexte.

- **Déterministe :** $\mathbf{a}_t=\pi(\mathbf{s}_t)$. Exemple, la politique gloutonne :

```math
\pi_{\text{greedy}}(\mathbf{s}_t)\doteq\arg\max_{\mathbf{a}}Q^\pi(\mathbf{s}_t,\mathbf{a})
```

- **Stochastique :** $\mathbf{a}_t\sim\pi(\cdot\mid\mathbf{s}_t)$. Exemple, la politique gaussienne :

```math
\pi_{\text{gaussian}}(\mathbf{a}\mid\mathbf{s})
\doteq
\mathbb{P}_{A\sim\mathcal{N}(\mu(\mathbf{s}),\Sigma)}\bigl[A_t=\mathbf{a}\mid S_t=\mathbf{s}\bigr]
```

### 2.7 Trajectoire

Une **trajectoire** $\tau$ est une séquence complète d'états et d'actions jusqu'à la terminaison, peu importe l'issue.

```math
\tau=\mathbf{s}_1,\mathbf{a}_1,r_2,\mathbf{s}_2,\mathbf{a}_2,r_3,\ldots,\mathbf{s}_T,\mathbf{a}_T,r_{T+1}
```

**Probabilité d'une trajectoire**, notée $\tau\sim\pi(\tau)$ :

```math
\pi(\tau)=p(\mathbf{s}_1)\prod_{t=1}^{T}p(\mathbf{s}_{t+1}\mid\mathbf{s}_t,\mathbf{a}_t)\,\pi(\mathbf{a}_t\mid\mathbf{s}_t)
\qquad\text{(politique stochastique)}
```

```math
\pi(\tau)=p(\mathbf{s}_1)\prod_{t=1}^{T}p\bigl(\mathbf{s}_{t+1}\mid\mathbf{s}_t,\pi(\mathbf{s}_t)\bigr)
\qquad\text{(politique déterministe)}
```

### 2.8 Modèle

Le **modèle** $p$ regroupe les règles qui gouvernent l'environnement. En RL **sans modèle**, on n'y a pas accès. On le définit comme une distribution de probabilité qui satisfait la propriété de Markov :

```math
p(\mathbf{s}',r\mid\mathbf{s},\mathbf{a})\doteq\mathbb{P}\bigl[S_{t+1}=\mathbf{s}',R_{t+1}=r\mid S_t=\mathbf{s},A_t=\mathbf{a}\bigr]
```

```math
p(\mathbf{s}'\mid\mathbf{s},\mathbf{a})
=\sum_{r\in\mathcal{R}}p(\mathbf{s}',r\mid\mathbf{s},\mathbf{a}),
\qquad
\sum_{\mathbf{s}'\in\mathcal{S}}p(\mathbf{s}'\mid\mathbf{s},\mathbf{a})=1
```

**Intuition :** un bateau à la dérive. L'état est vos coordonnées. Le modèle regroupe les courants, les marées et le vent. Un **processus de Markov** $\langle\mathcal{S},p,\mathbf{s}_0\rangle$ est un MDP sans action ni récompense : $p(\mathbf{s}'\mid\mathbf{s})$.

### 2.9 Récompense, retour et objectif

La **récompense** $r_t\in\mathcal{R}\subset\mathbb{R}$ est le retour d'information immédiat de l'environnement. L'agent la reçoit **après** avoir agi. Notation abrégée : $r_t\doteq r(\mathbf{s}_{t-1},\mathbf{a}_{t-1},\mathbf{s}_t)$.

Version à deux arguments :

```math
r(\mathbf{s},\mathbf{a})\doteq\mathbb{E}\bigl[R_{t+1}\mid S_t=\mathbf{s},A_t=\mathbf{a}\bigr]
=\sum_{r\in\mathcal{R}}\sum_{\mathbf{s}'\in\mathcal{S}}p(\mathbf{s}',r\mid\mathbf{s},\mathbf{a})\,r(\mathbf{s},\mathbf{a},\mathbf{s}')
```

Le **retour** $G_t$ est la somme des récompenses futures de $t$ jusqu'à l'horizon $T$ :

```math
G_t(\tau)\doteq\sum_{t'=t}^{T}r(\mathbf{s}_{t'},\mathbf{a}_{t'},\mathbf{s}_{t'+1})
```

On écrit $G(\tau)$ pour le retour d'une trajectoire complète.

**Objectif du RL (formel) :** maximiser le total des récompenses accumulées au cours d'une trajectoire.

```math
\pi^\star=\arg\max_\pi\mathbb{E}_{\tau\sim\pi}\bigl[G(\tau)\bigr]
=\arg\max_\pi\sum_{t=1}^{T}\mathbb{E}_{(\mathbf{s}_t,\mathbf{a}_t,\mathbf{s}_{t+1})\sim\pi(\tau)}\bigl[r(\mathbf{s}_t,\mathbf{a}_t,\mathbf{s}_{t+1})\bigr]
```

#### Facteur d'actualisation

Une récompense reçue maintenant vaut plus qu'une récompense reçue plus tard. On introduit le **facteur d'actualisation** (*discount factor*) $\gamma$, avec $0\le\gamma\le1$ :

```math
G_t(\tau)\doteq\sum_{t'=t}^{T}\gamma^{\,t'-t}\,r(\mathbf{s}_{t'},\mathbf{a}_{t'},\mathbf{s}_{t'+1})
=r_{t+1}+\gamma r_{t+2}+\gamma^2r_{t+3}+\cdots
=r_{t+1}+\gamma G_{t+1}
```

| $\gamma$ | Comportement de l'agent |
|---|---|
| $\to0$ | **Myope** : il ne considère que la récompense immédiate |
| $0.5$ | Les poids sont $1,\ 0.5,\ 0.25,\ 0.125,\ \ldots$ |
| $\to1$ | Il ne distingue pas les récompenses présentes et futures |

### 2.10 Le cycle d'interaction

Pour chaque temps $t=0,1,2,\ldots,T$ :

1. L'agent **observe** l'environnement : $\mathbf{s}_t\in\mathcal{S}$.
2. Il **choisit et exécute** une action : $\mathbf{a}_t\in\mathcal{A}(\mathbf{s}_t)$.
3. L'environnement renvoie une **récompense** : $r_{t+1}\in\mathcal{R}$.
4. Il renvoie aussi le **nouvel état** : $\mathbf{s}_{t+1}\in\mathcal{S}$.

![Cycle d'interaction agent-environnement](../assets/rl/01-foundations/agent-environment-loop.svg)

**Exemple (Pac-Man) :** les récompenses reçues au fil d'une trajectoire sont $r_2=+1$, $r_3=0$, $r_4=+1$, puis $r_T=+100$ à la victoire. La trajectoire se termine alors.

---

## 3. L'univers du point de vue de l'agent

### 3.1 Quelle information l'agent peut-il utiliser ?

**L'agent ne connaît pas :**

- le fonctionnement de l'environnement;
- la définition de la fonction de récompense;
- les conditions d'échec ou de succès d'une trajectoire.

**L'agent sait :**

- qu'une bonne action est récompensée et qu'une mauvaise est punie;
- que plus il reçoit de récompenses, mieux c'est.

Une simple association état-récompense ne suffit pas. Une récompense **prise seule** dit peu de chose. Elle peut venir d'une action très ancienne. Mettre son parachute avant de sauter en est un exemple.

Pour évaluer ses actions, l'agent doit garder une **vue d'ensemble** de la trajectoire. La seule quantité qui le permet est le **retour** :

```math
G_1(\tau)=r_2+r_3+r_4+\cdots+r_T
\qquad(\gamma=1)
```

Le retour permet seulement de dire qu'une trajectoire $\tau$ est meilleure qu'une autre $\tau'$. Il ne dit pas **quelle partie** de $\tau$ est la cause. L'agent a donc besoin d'un moyen de comparer les **segments** d'une trajectoire, sans perdre la vue d'ensemble.

### 3.2 Trois points de vue : $V^\pi$, $Q^\pi$ et $\pi$

- $V^\pi(\mathbf{s})$ : la valeur d'**être dans l'état** $\mathbf{s}$, puis de suivre la politique $\pi$.
- $Q^\pi(\mathbf{s},\mathbf{a})$ : la valeur d'**exécuter l'action** $\mathbf{a}$ à partir de $\mathbf{s}$, puis de suivre $\pi$.
- $\pi(\mathbf{s})$ : l'utilité d'**agir selon une politique** particulière.

Ces trois idées reviennent constamment en RL. Le **dilemme fondamental** est de savoir lequel apprendre (et optimiser) : $\pi^\star$, $V^\star$ ou $Q^\star$.

### 3.3 Fonction de valeur d'action $Q^\pi$

$Q^\pi(\mathbf{s}_t,\mathbf{a}_t)$ répond à la question : « À quel point cette action est-elle bonne à partir de cet état ? » C'est le retour espéré si on prend $\mathbf{a}_t$, puis qu'on suit $\pi$ jusqu'à la fin.

```math
\begin{aligned}
Q^\pi(\mathbf{s}_t,\mathbf{a}_t)
&=\mathbb{E}_{\tau\sim\pi}\bigl[G_t\mid S_t=\mathbf{s},A_t=\mathbf{a}\bigr]\\
&=\mathbb{E}_{\tau\sim\pi}\bigl[r_{t+1}+\gamma G_{t+1}\mid S_t=\mathbf{s},A_t=\mathbf{a}\bigr]\\
&=\mathbb{E}_{\mathbf{s}_{t+1}\sim p(\cdot\mid\mathbf{s}_t,\mathbf{a}_t)}\Bigl[r_{t+1}+\gamma\,\mathbb{E}_{\mathbf{a}_{t+1}\sim\pi(\cdot\mid\mathbf{s}_{t+1})}\bigl[Q^\pi(\mathbf{s}_{t+1},\mathbf{a}_{t+1})\bigr]\Bigr]\\
&=\sum_{\mathbf{s}'}p(\mathbf{s}'\mid\mathbf{s}_t,\mathbf{a}_t)\Bigl[r_{t+1}+\gamma\sum_{\mathbf{a}'}\pi(\mathbf{a}'\mid\mathbf{s}')\,Q^\pi(\mathbf{s}',\mathbf{a}')\Bigr]
\end{aligned}
```

### 3.4 Fonction de valeur d'état $V^\pi$

$V^\pi(\mathbf{s}_t)$ répond à la question : « À quel point cet état est-il bon ? »

```math
\begin{aligned}
V^\pi(\mathbf{s}_t)
&=\mathbb{E}_{\tau\sim\pi}\bigl[G_t\mid S_t=\mathbf{s}\bigr]\\
&=\mathbb{E}_{\mathbf{a}_t\sim\pi(\cdot\mid\mathbf{s}_t)}\bigl[Q^\pi(\mathbf{s}_t,\mathbf{a}_t)\bigr]\\
&=\mathbb{E}_{\mathbf{a}_t\sim\pi(\cdot\mid\mathbf{s}_t)}\Bigl[\mathbb{E}_{\mathbf{s}_{t+1}\sim p(\cdot\mid\mathbf{s}_t,\mathbf{a}_t)}\bigl[r_{t+1}+\gamma V^\pi(\mathbf{s}_{t+1})\bigr]\Bigr]\\
&=\sum_{\mathbf{a}}\pi(\mathbf{a}\mid\mathbf{s}_t)\sum_{\mathbf{s}'}p(\mathbf{s}'\mid\mathbf{s}_t,\mathbf{a})\bigl[r_{t+1}+\gamma V^\pi(\mathbf{s}')\bigr]
\end{aligned}
```

**Lecture des diagrammes de la source :**

- Pour $Q^\pi$ : on part de $(\mathbf{s},\mathbf{a})$. Le modèle $p$ choisit $\mathbf{s}'$, puis la politique $\pi$ choisit $\mathbf{a}'$.
- Pour $V^\pi$ : on part de $\mathbf{s}$. La politique $\pi$ choisit $\mathbf{a}$, puis le modèle $p$ choisit $\mathbf{s}'$.

Ces équations sont les **équations de Bellman** pour une politique $\pi$ donnée.

### 3.5 Équations d'optimalité de Bellman

Les fonctions de valeur **optimales** donnent le retour espéré si l'agent agit de façon optimale **à partir de ce point**.

```math
Q^\star(\mathbf{s}_t,\mathbf{a}_t)=\max_\pi Q^\pi(\mathbf{s}_t,\mathbf{a}_t)
=\sum_{\mathbf{s}'}p(\mathbf{s}'\mid\mathbf{s}_t,\mathbf{a}_t)\Bigl[r_{t+1}+\gamma\max_{\mathbf{a}'}Q^\star(\mathbf{s}',\mathbf{a}')\Bigr]
```

```math
V^\star(\mathbf{s}_t)=\max_\pi V^\pi(\mathbf{s}_t)
=\max_{\mathbf{a}}\sum_{\mathbf{s}'}p(\mathbf{s}'\mid\mathbf{s}_t,\mathbf{a})\bigl[r_{t+1}+\gamma V^\star(\mathbf{s}')\bigr]
```

**Différence avec $V^\pi$ et $Q^\pi$ :** la moyenne pondérée par $\pi$ est remplacée par un **maximum** sur les actions.

![Arbre de mise à jour de Bellman optimal](../assets/rl/01-foundations/bellman-optimality-tree.svg)

### 3.6 Et ensuite ?

La suite du module sépare les problèmes de PDS selon la connaissance du modèle :

| Modèle | Famille | Méthodes |
|---|---|---|
| Connu **et** parfait | Programmation dynamique (exacte) | Itération de $Q$-valeur, itération de politique |
| Inconnu **ou** imparfait | RL basé sur les **valeurs** | Monte-Carlo avec départ exploratoire, différence temporelle ($Q$-learning tabulaire) |
| Inconnu **ou** imparfait | RL par **recherche de politique** | Voir [04-policy-gradients.md](04-policy-gradients.md) |

Voir [02-tabular-algorithms.md](02-tabular-algorithms.md).

---

## 4. Pour aller plus loin : horizon infini

Quand l'environnement n'a **pas de terminaison** ($T=\infty$), la séquence ne se découpe pas en épisodes. C'est une **tâche continue**.

**Problème 1 :** le retour pourrait être infini. **Solution :** prendre $\gamma<1$. Si les récompenses sont bornées, le retour est fini.

```math
G_t(\tau)\doteq\sum_{t'=t}^{\infty}\gamma^{\,t'-t}\,r(\mathbf{s}_{t'},\mathbf{a}_{t'},\mathbf{s}_{t'+1})
```

**Problème 2 :** comme la trajectoire ne finit jamais, quand commencer à apprendre ? Comment structurer l'expérience ? Pistes : apprentissage **en ligne** (*online*), apprentissage **continu** (*continual learning*), **méta-RL**.

---

## 5. À retenir

- Le RL apprend une politique à partir de **récompenses**, sans étiquettes.
- Les données sont **séquentielles** et **non i.i.d.**
- Un MDP est le tuple $\langle\mathcal{S},\mathcal{A},r,p,\mathbf{s}_0\rangle$ avec la propriété de Markov.
- L'objectif est $\pi^\star=\arg\max_\pi\mathbb{E}_{\tau\sim\pi}[G(\tau)]$.
- $V^\pi$, $Q^\pi$ et $\pi$ sont liés par les équations de Bellman. Le maximum remplace la moyenne pour obtenir $V^\star$ et $Q^\star$.
