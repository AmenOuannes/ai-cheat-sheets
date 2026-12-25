# Architectures de réseaux profonds

## 1. Convolution et traitement des images

### 1.1 Qu’est-ce qu’une convolution ?

Une convolution combine deux fonctions. En traitement d’images, elle permet d’appliquer un **filtre**, aussi appelé *noyau*, sur une image.

Forme continue :

```math
(f * g)(x)=\int_{-\infty}^{\infty}f(x-t)g(t)\,dt
```

Forme discrète :

```math
(f * g)(x)=\sum_{t=-\infty}^{\infty}f(x-t)g(t)
```

**Intuition :** on déplace le noyau sur les données. À chaque position, on multiplie les valeurs qui se superposent, puis on additionne les résultats.

Pour une image, le même principe s’applique dans **deux dimensions**. La valeur de chaque pixel de sortie dépend d’un voisinage de pixels de l’image d’entrée.

![Application d’un noyau sur une image — diapositive 4](../assets/ml/week-10/04.png)

### 1.2 Lien avec l’estimation de densité

Une impulsion de Dirac décalée permet de représenter une observation située en $u$. Sa convolution avec une fonction décale cette fonction :

```math
f(x)*\delta(x-u)=f(x-u)
```

En estimation de densité à noyau, on place une copie du noyau $K$ sur chaque observation $x_t$, puis on additionne ces copies :

```math
\hat p(x)=\frac{1}{Nh}\sum_{t=1}^{N}K\left(\frac{x-x_t}{h}\right)
```

- $N$ : nombre d’observations.
- $h$ : largeur du noyau. Elle contrôle le lissage.
- $x_t$ : position de l’observation $t$.

**À retenir :** la convolution sert à combiner une structure locale avec des données, qu’il s’agisse d’une image ou d’observations statistiques.

### 1.3 Filtres classiques

Les valeurs d’un noyau déterminent son effet :

| Filtre | Effet | Idée principale |
|---|---|---|
| Identité | Conserve l’image | Seul le pixel central contribue. |
| Flou gaussien | Lisse l’image | Fait une moyenne pondérée des pixels voisins. |
| Détection de contours | Met en évidence les changements brusques | Compare le centre à ses voisins. |
| Netteté | Renforce les détails | Augmente le poids du centre et soustrait une partie des voisins. |

Exemples de noyaux :

```math
K_{\text{flou}}=\frac{1}{16}
\begin{bmatrix}
1&2&1\\
2&4&2\\
1&2&1
\end{bmatrix}
\qquad
K_{\text{contours}}=
\begin{bmatrix}
-1&-1&-1\\
-1&8&-1\\
-1&-1&-1
\end{bmatrix}
```

![Effets de plusieurs filtres — diapositive 5](../assets/ml/week-10/05.png)

### 1.4 Opérateur de Sobel

Sobel détecte les **arêtes** en estimant les variations d’intensité dans deux directions. Le cours présente deux convolutions :

```math
G_x=
\begin{bmatrix}
1&0&-1\\
2&0&-2\\
1&0&-1
\end{bmatrix}*A
\qquad
G_y=
\begin{bmatrix}
1&2&1\\
0&0&0\\
-1&-2&-1
\end{bmatrix}*A
```

On combine ensuite leurs résultats :

```math
G=\sqrt{G_x^2+G_y^2}
```

Une valeur élevée de $G$ indique un changement local marqué, donc une arête probable. Le signe des noyaux dépend de la convention choisie; leur rôle est de mesurer les variations dans deux directions perpendiculaires.

![Image avant et après Sobel — diapositive 6](../assets/ml/week-10/06.png)

---

## 2. Réseaux de neurones à convolution (CNN)

### 2.1 Principe

Un CNN utilise des convolutions **dont les valeurs des filtres sont apprises** pendant l’entraînement. Il n’est donc pas nécessaire de définir à la main tous les filtres utiles.

Le type de convolution dépend de la structure des données :

- **1D** : données temporelles, comme le son.
- **2D** : données spatiales, comme les images.
- **3D** : données spatio-temporelles, comme les vidéos.

Un CNN exploite des **motifs locaux** et réutilise les mêmes poids à plusieurs positions. Cela demande moins de paramètres qu’une connexion distincte entre chaque pixel et chaque neurone d’une grande couche pleinement connectée.

**Nuance importante :** la convolution est surtout *équivariante* à la translation : déplacer un motif dans l’entrée déplace aussi sa réponse dans la carte de caractéristiques. Le pooling et les traitements suivants peuvent rendre la prédiction **moins sensible** à la position exacte du motif.

### 2.2 Composants

1. **Convolution :** extrait des caractéristiques avec des filtres appris.
2. **Fonction d’activation, comme ReLU :** introduit une non-linéarité.
3. **Pooling :** réduit les dimensions spatiales d’une carte de caractéristiques.
4. **Couches répétées :** construisent des caractéristiques de plus en plus complexes.
5. **Couches de sortie :** produisent une prédiction, souvent au moyen de couches pleinement connectées dans les CNN de classification classiques.

Deux formes de pooling :

- **Max pooling :** conserve la plus grande valeur d’une fenêtre.
- **Average pooling :** calcule la moyenne des valeurs d’une fenêtre.

![Enchaînement convolutions, ReLU et pooling — diapositive 8](../assets/ml/week-10/08.png)

### 2.3 Hiérarchie des caractéristiques

À mesure que les couches s’enchaînent, le réseau peut combiner des caractéristiques simples pour former des caractéristiques complexes :

```math
\text{bords et textures}
\;\longrightarrow\;
\text{formes et parties}
\;\longrightarrow\;
\text{objets ou catégories}
```

![Composition de caractéristiques — diapositive 9](../assets/ml/week-10/09.png)

---

## 3. Architectures de CNN

### 3.1 LeNet-5

LeNet-5 est un CNN classique proposé dans les années 1990, notamment pour la reconnaissance de documents.

- **Structure indiquée dans le cours :** 3 couches de convolution, 2 couches d’*average pooling* et 2 couches pleinement connectées.
- **Taille :** environ 60 000 paramètres.
- **Importance :** démontre qu’une succession de convolutions et de réductions spatiales peut servir à reconnaître des motifs visuels.

![Architecture LeNet-5 — diapositive 10](../assets/ml/week-10/10.png)

### 3.2 AlexNet

AlexNet est associé à la percée des CNN dans la reconnaissance d’objets lors du concours ImageNet **2012**.

- Conçu pour utiliser efficacement les **GPU**.
- Utilise des convolutions, du **max pooling** et des couches pleinement connectées.
- Ses représentations apprises peuvent être réutilisées en **apprentissage par transfert**.

**Correction utile pour le quiz :** la diapositive 11 indique « 8 couches de convolution, puis 3 couches pleinement connectées ». La description habituelle d’AlexNet est plutôt **8 couches apprises au total : 5 couches de convolution et 3 couches pleinement connectées**.

### 3.3 VGG

VGG mise sur une architecture **plus profonde et régulière** :

- Convolutions de taille $3\times3$.
- Max pooling de taille $2\times2$.
- Dans VGG-16 : 16 couches avec poids appris, dont 3 couches pleinement connectées.

**Idée clé :** répéter de petits filtres permet d’augmenter la profondeur du réseau tout en gardant une structure simple.

**Correction historique :** la diapositive 12 associe VGG au concours ImageNet 2013. VGG est surtout associé aux résultats ImageNet **2014**. Pour réviser le concept, retiens avant tout sa profondeur et ses filtres $3\times3$.

### 3.4 ResNet

ResNet introduit les **connexions résiduelles** (*skip connections*). Un bloc apprend une transformation $F(x)$, puis ajoute directement son entrée :

```math
y=F(x)+x
```

Ainsi, le signal peut emprunter un chemin direct à travers le bloc.

**Pourquoi est-ce utile ?**

- Facilite l’optimisation des réseaux très profonds.
- Aide la propagation de l’information et du gradient.
- Permet au bloc d’apprendre une **correction** plutôt que de reconstruire toute la transformation.
- Si $F(x)$ est proche de zéro, le bloc peut conserver une sortie proche de $x$.

Le cours mentionne un taux d’erreur **top 5 de 3,57 %** pour la compétition ImageNet 2015.

![Bloc résiduel et connexion directe — diapositive 13](../assets/ml/week-10/13.png)

### 3.5 DenseNet

Dans un **bloc dense**, chaque couche reçoit les sorties de **toutes les couches précédentes**. Les caractéristiques sont donc réutilisées à plusieurs endroits.

Le cours donne, pour $L$ couches, un nombre de connexions directes de :

```math
\frac{L(L+1)}{2}
```

En pratique, l’architecture comporte des **blocs denses** séparés par des opérations de convolution et de pooling. Chaque couche du bloc peut rester relativement étroite.

**Différence à retenir :**

- **ResNet :** ajoute une entrée précédente à une transformation résiduelle.
- **DenseNet :** donne à chaque couche accès aux caractéristiques de toutes les couches précédentes du bloc.

![Connexions entre couches dans DenseNet — diapositive 15](../assets/ml/week-10/15.png)

### 3.6 EfficientNet

EfficientNet cherche un bon compromis entre **performance** et **ressources de calcul**. Il ajuste ensemble trois dimensions :

| Dimension | Ce qui change | Facteur du cours |
|---|---|---|
| Profondeur | Nombre de couches | $\alpha^\phi$ |
| Largeur | Nombre de canaux | $\beta^\phi$ |
| Résolution | Taille de l’image d’entrée | $\gamma^\phi$ |

Le facteur $\phi$ règle l’augmentation globale. Les valeurs de $\alpha$, $\beta$ et $\gamma$ sont choisies expérimentalement. Le cours donne la contrainte approximative :

```math
\alpha\beta^2\gamma^2\approx 2
```

**Pourquoi ajuster les trois ensemble ?** Une image plus détaillée peut nécessiter un réseau assez large et profond pour exploiter ces détails.

Les versions **B0 à B7** offrent différents compromis. Le cours souligne leur intérêt pour les appareils mobiles et le traitement en périphérie (*edge computing*).

![Largeur, profondeur, résolution et ajustement composé — diapositive 18](../assets/ml/week-10/18.png)

### 3.7 U-Net

Les architectures précédentes sont présentées surtout pour la **classification** : produire une catégorie pour une image. U-Net vise notamment la **segmentation** : déterminer à quelle région ou classe appartient chaque pixel.

U-Net comporte deux chemins :

1. **Chemin de compression :** réduit progressivement les dimensions spatiales et extrait le contexte.
2. **Chemin d’expansion :** reconstruit une sortie spatiale, donc une image de prédictions.

Des **connexions directes** entre les deux chemins transmettent des détails spatiaux à l’expansion. Elles aident à conserver la position des structures à segmenter.

Le réseau a été proposé pour l’**imagerie biomédicale** et est **pleinement convolutionnel** : il produit une image plutôt qu’une seule classe.

![Architecture en U et connexions entre les deux chemins — diapositive 21](../assets/ml/week-10/21.png)

### 3.8 Comparaison rapide

| Architecture | Idée distinctive | Usage ou intérêt |
|---|---|---|
| LeNet-5 | CNN classique compact | Reconnaissance de documents |
| AlexNet | CNN profond entraîné sur GPU | Classification et transfert |
| VGG | Répétition de petits filtres $3\times3$ | Étudier l’effet de la profondeur |
| ResNet | Addition de connexions résiduelles | Entraîner des réseaux très profonds |
| DenseNet | Réutilisation dense des caractéristiques | Circulation de l’information entre couches |
| EfficientNet | Ajustement conjoint de trois dimensions | Compromis précision–ressources |
| U-Net | Compression, expansion et liens spatiaux | Segmentation pixel par pixel |

---

## 4. Génération d’images

### 4.1 Optimiser une entrée plutôt que les poids

Une méthode consiste à choisir une sortie désirée et à **modifier l’entrée** $x$ pour que le réseau la produise. Les poids du réseau $\theta$ restent fixes :

```math
\Delta x=-\eta\frac{\partial E(x\mid\theta)}{\partial x}
```

- $E$ : erreur liée à l’objectif.
- $\eta$ : taille du pas.
- $\partial E/\partial x$ : direction dans laquelle modifier l’entrée.

**Différence avec l’entraînement habituel :** on optimise ici les **pixels ou données d’entrée**, et non les poids du modèle.

### 4.2 DeepDream et transfert de style

**DeepDream** modifie une image pour accentuer des motifs qui activent certaines parties d’un réseau.

Le **transfert de style** cherche à réunir :

- Le **contenu** d’une image $p$.
- Le **style** d’une image $a$.
- Une nouvelle image $x$, optimisée pour conserver le premier et adopter le second.

Les caractéristiques de convolution servent à comparer le contenu. Une **matrice de Gram** des activations sert à représenter des relations entre caractéristiques liées au style.

![Images de contenu, de style et pertes associées — diapositive 24](../assets/ml/week-10/24.png)

### 4.3 Réseaux antagonistes génératifs (GAN)

Un GAN entraîne deux réseaux qui ont des objectifs opposés :

- **Générateur :** crée des données qui ressemblent aux vraies données.
- **Discriminateur :** tente de distinguer les vraies données des données générées.

Le générateur essaie d’améliorer ses sorties à partir des réponses du discriminateur. L’ensemble apprend à partir d’exemples réels, sans exiger une étiquette de qualité pour chaque image générée.

**Exemple du cours :** traduction image à image au moyen de GAN conditionnels.

![Rôle du générateur et du discriminateur — diapositive 26](../assets/ml/week-10/26.png)

**Forces :** les GAN ont joué un rôle important dans la production d’images réalistes, notamment avec StyleGAN.

**Limites :**

- L’équilibre entre les deux réseaux est difficile à maintenir.
- Le discriminateur peut apprendre plus vite que le générateur.
- **Effondrement sur un mode (*mode collapse*) :** le générateur produit trop souvent des résultats similaires et couvre mal la diversité des données.
- Le réalisme et la qualité ne sont pas garantis.
- L’entraînement peut demander beaucoup de calculs.

---

## 5. Traitement de séquences

### 5.1 Réseaux récurrents (RNN)

Un réseau *feedforward* traite une entrée sans conserver directement l’état de l’entrée précédente. Un **RNN** utilise un état caché qui circule d’un pas de temps au suivant.

Schéma conceptuel :

```math
(x_t,h_{t-1})\longrightarrow h_t\longrightarrow o_t
```

- $x_t$ : entrée au temps $t$.
- $h_{t-1}$ : état venant du temps précédent.
- $h_t$ : nouvel état.
- $o_t$ : sortie.

Pour comprendre et entraîner le RNN, on peut le **dérouler dans le temps** : chaque pas apparaît alors comme une copie du même réseau, avec des poids partagés.

![RNN déroulé dans le temps — diapositive 28](../assets/ml/week-10/28.png)

### 5.2 LSTM

Un **LSTM** est une cellule récurrente conçue pour mieux conserver l’information utile sur de longues séquences.

Le cours présente :

- Un **état de mémoire**.
- Un mécanisme d’**entrée** de l’information.
- Un mécanisme d’**oubli** de l’information.
- Un mécanisme de **sortie** de l’information.

Ces mécanismes contrôlent ce qui est conservé, modifié ou transmis. Ils aident à limiter la **disparition du gradient**, problème fréquent dans les RNN classiques.

![Cellule LSTM et mécanismes de contrôle — diapositive 29](../assets/ml/week-10/29.png)

### 5.3 Variantes

- **BiLSTM :** lit une séquence dans les deux directions. Un élément peut ainsi profiter du contexte situé avant **et** après lui. C’est utile, par exemple, en traitement de la langue.
- **GRU :** simplifie la cellule LSTM, notamment en combinant des mécanismes liés à l’entrée et à l’oubli. Il vise un compromis entre complexité et performance.

### 5.4 Forces et limites des LSTM

**Forces :**

- Capturent des relations entre éléments éloignés.
- Ont été utilisés pour la traduction et la reconnaissance de la parole.
- Contrôlent mieux la disparition du gradient que les RNN classiques.

**Limites :**

- Cellules complexes et nombreuses valeurs à apprendre.
- Entraînement potentiellement long.
- Risque de surapprentissage, surtout avec peu de données.

---

## 6. Réseaux autoattentifs et transformeurs

### 6.1 Idée générale

Un **transformeur** utilise l’attention pour établir des liens entre les éléments d’une séquence. Contrairement à un RNN, il n’a **pas besoin de récurrence** pour relier deux éléments éloignés.

Les calculs d’attention peuvent être effectués en parallèle, ce qui facilite l’utilisation des GPU. Le modèle transformeur présenté dans le cours comprend un **encodeur** et un **décodeur**.

Pour du texte, l’entrée combine :

```math
\text{représentation du mot}+\text{information sur sa position}
```

L’information de position est nécessaire parce que le mécanisme d’attention, à lui seul, n’indique pas l’ordre des mots.

### 6.2 Encodeur et décodeur

**Encodeur :** construit des représentations contextuelles de la séquence d’entrée. Il utilise notamment l’attention à plusieurs têtes et des transformations supplémentaires.

**Décodeur :** produit la séquence de sortie. Il utilise :

- Une **attention masquée** sur les éléments de sortie déjà disponibles : elle empêche d’utiliser les mots futurs lors de la prédiction.
- Une attention qui relie la sortie aux représentations de l’entrée fournies par l’encodeur.
- Une sortie probabiliste pour choisir, entre autres, le prochain mot.

L’architecture comporte aussi des opérations de normalisation et des couches pleinement connectées.

![Architecture encodeur–décodeur du transformeur — diapositive 33](../assets/ml/week-10/33.png)

### 6.3 Requêtes, clés et valeurs

Le mécanisme d’attention utilise trois représentations obtenues à partir des données $X$ :

```math
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
```

- **Requête $Q$ :** information recherchée par un élément.
- **Clé $K$ :** information utilisée pour établir la pertinence d’un autre élément.
- **Valeur $V$ :** information transmise après la pondération.

La formule du cours est :

```math
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

**Lecture de la formule :**

1. $QK^\top$ calcule les scores de correspondance entre éléments.
2. La division par $\sqrt{d_k}$ limite l’amplitude de ces scores et aide à stabiliser l’entraînement.
3. `softmax` convertit les scores en poids d’attention.
4. Le produit avec $V$ combine les informations selon ces poids.

Chaque **tête d’attention** possède ses propres matrices de poids et peut apprendre des relations différentes.

![Calcul des requêtes, clés, valeurs et poids d’attention — diapositive 35](../assets/ml/week-10/35.png)

### 6.4 Grands modèles de langue

**BERT :**

- Famille fondée sur des représentations construites avec des **encodeurs** de transformeur.
- Utile pour analyser le contexte d’un texte.
- Le cours le présente comme un modèle central en traitement automatique de la langue.

**GPT :**

- Famille de modèles génératifs fondés sur des transformeurs.
- Produit du texte en prédisant la suite d’une séquence.
- Le cours relie ChatGPT aux modèles GPT et à l’apprentissage par renforcement avec rétroaction humaine (**RLHF**).

**Attention aux chiffres de la diapositive 38 :** l’architecture et le nombre de paramètres de GPT-4 n’étaient pas divulgués dans le cours. Les chiffres donnés à son sujet sont des **estimations**, pas des caractéristiques confirmées.

### 6.5 Vision Transformers (ViT)

Un **ViT** adapte les transformeurs aux images :

1. Découpe l’image en **tuiles** (*patches*) de taille fixe.
2. Transforme chaque tuile en vecteur.
3. Ajoute une information de position.
4. Donne la séquence de vecteurs à un encodeur transformeur.
5. Utilise la représentation obtenue pour la prédiction.

Les tuiles permettent au modèle de relier des régions **éloignées** de l’image sans employer de couches de convolution dans l’architecture ViT décrite ici.

**Limite importante :** de bonnes performances peuvent exiger beaucoup de données et de calculs.

![Découpage de l’image et architecture ViT — diapositive 40](../assets/ml/week-10/40.png)

### 6.6 RNN/LSTM ou transformeur ?

| Question | RNN / LSTM | Transformeur |
|---|---|---|
| Comment relie-t-il les éléments ? | Par un état transmis au fil de la séquence | Par l’attention entre éléments |
| Utilise-t-il la récurrence ? | Oui | Non |
| Calcul parallélisable sur la séquence ? | Limité par le traitement successif | Plus adapté au calcul parallèle |
| Comment gère-t-il les relations distantes ? | Par la mémoire, mieux contrôlée dans un LSTM | Par des liens d’attention directs |

---

## 7. Modèles de diffusion

### 7.1 Deux processus opposés

Un modèle de diffusion apprend à générer des données en reliant **image nette** et **bruit**.

**Diffusion avant :** on ajoute progressivement du bruit à une image :

```math
x_0\longrightarrow x_1\longrightarrow\cdots\longrightarrow x_T
```

- $x_0$ : image de départ.
- $x_T$ : état devenu essentiellement du bruit.
- Le bruit est typiquement **gaussien**.
- Une *cédule de bruit* détermine combien de bruit est ajouté à chaque étape.

![Diffusion avant : de l’image au bruit — diapositive 42](../assets/ml/week-10/42.png)

**Diffusion arrière :** un réseau apprend à retirer progressivement le bruit :

```math
x_T\longrightarrow x_{T-1}\longrightarrow\cdots\longrightarrow x_0
```

Une fois ce mécanisme appris, on peut partir d’un **nouvel échantillon de bruit** pour générer une nouvelle image.

![Diffusion arrière : du bruit à l’image — diapositive 43](../assets/ml/week-10/43.png)

### 7.2 Entraînement et conditionnement

Pendant l’entraînement :

- On produit des exemples bruités à partir de vraies images.
- Le réseau apprend à retirer ou à prédire le bruit.
- On lui indique le **niveau de bruit** correspondant à l’étape courante.
- Un **U-Net** sert souvent de réseau de débruitage.

La génération peut être **conditionnée** par une classe ou par une requête texte convertie en représentation vectorielle. Cette condition guide le résultat vers le contenu demandé.

### 7.3 Forces et limites

**Forces :**

- Génération d’images de haute qualité.
- Souplesse pour représenter des distributions de données complexes.
- Possibilité d’adapter la méthode à différents types de données.

**Limites :**

- Entraînement coûteux en calculs.
- Génération potentiellement lente, car elle demande plusieurs étapes de débruitage.

Le cours cite DALL·E, Midjourney et Stable Diffusion parmi les systèmes de génération d’images liés à cette famille de méthodes.

---

## 8. Questions de révision — réponses courtes

**1. Quelle est la différence entre un filtre classique et un filtre de CNN ?**  
Un filtre classique a des valeurs définies à l’avance. Le CNN apprend les valeurs de ses filtres pendant l’entraînement.

**2. Pourquoi utiliser le pooling ?**  
Pour réduire les dimensions spatiales et résumer l’information d’un voisinage.

**3. Qu’apprend un bloc ResNet ?**  
Une transformation résiduelle $F(x)$, ajoutée à l’entrée $x$.

**4. Qu’est-ce qui distingue DenseNet de ResNet ?**  
DenseNet transmet à chaque couche les caractéristiques de toutes les couches précédentes du bloc. ResNet ajoute une entrée à une sortie résiduelle.

**5. Quelles dimensions EfficientNet ajuste-t-il ensemble ?**  
La profondeur, la largeur et la résolution de l’image.

**6. Pourquoi U-Net utilise-t-il des connexions entre compression et expansion ?**  
Pour transmettre des détails spatiaux utiles à une segmentation précise.

**7. Quels réseaux composent un GAN ?**  
Un générateur qui crée des données et un discriminateur qui distingue les données réelles des données générées.

**8. Qu’est-ce que le *mode collapse* ?**  
Une perte de diversité : le générateur produit un nombre limité de types de résultats.

**9. Pourquoi un LSTM aide-t-il avec les longues séquences ?**  
Ses mécanismes contrôlent la mémoire et limitent la disparition du gradient.

**10. Que calcule $QK^\top$ dans l’attention ?**  
Des scores de correspondance entre les requêtes et les clés.

**11. Pourquoi le décodeur masque-t-il une partie de son attention ?**  
Pour ne pas utiliser les éléments futurs quand il prédit le prochain élément.

**12. Comment un ViT traite-t-il une image ?**  
Il transforme les tuiles de l’image en une séquence de vecteurs avec des informations de position.

**13. Comment un modèle de diffusion produit-il une image ?**  
Il part du bruit et applique des étapes successives de débruitage apprises pendant l’entraînement.

**14. Quelle différence existe entre transfert de style et diffusion ?**  
Le transfert de style optimise une image pour combiner contenu et style. La diffusion apprend un processus de débruitage capable de générer de nouvelles images.
