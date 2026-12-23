# UBAMA Mathematical Formulations

> **Status:** Canonical analytical specification for **UBAMA (Uncertainty-Bounded Adaptive Moment Analysis)**. Every interval bound, incremental update rule, and termination certificate derived here avoids naive endpoint substitution and defines the formal soundness contract for `05_ubama_segmentation.py` through `12_ablation_study.py`.

---

## 1. Pixel Membership Bounds (`B-`, `B+`)

### 1.1 Discrete Image Grid & Coordinate Conventions

Let an input frame have height $H \in \mathbb{Z}_{>0}$ and width $W \in \mathbb{Z}_{>0}$ on the discrete non-negative spatial grid

$$\Omega = \{0, 1, \dots, W - 1\} \times \{0, 1, \dots, H - 1\},$$

where $x \in \{0, \dots, W - 1\}$ denotes the horizontal column index and $y \in \{0, \dots, H - 1\}$ denotes the vertical row index (matching row-major array storage `image[y, x]` in `01_dataset_preparation.py` and `02_hu_moments.py`). Crucially, $x \ge 0$ and $y \ge 0$ hold everywhere on $\Omega$.

For single-channel grayscale intensity $I: \Omega \to [0, 255]$ (or luminance projection of an RGB frame), foreground polarity is normalized such that higher normalized affinity corresponds to foreground membership in $[0, 1]$.

### 1.2 Bounded Pixel Representation & Uncertain Set

Instead of committing prematurely to a brittle binary mask $B(x, y) \in \{0, 1\}$ under noise, blur, illumination gradients, or partial occlusion, UBAMA represents foreground membership at each pixel $(x, y) \in \Omega$ as a closed sub-interval of $[0, 1]$:

$$[B^-(x, y),\; B^+(x, y)] \subseteq [0, 1], \qquad 0 \le B^-(x, y) \le B^+(x, y) \le 1.$$

- **Lower membership bound $B^-(x, y)$:** Certified conservative foreground core (minimum admissible foreground contribution at $(x, y)$).
- **Upper membership bound $B^+(x, y)$:** Liberal foreground envelope (maximum admissible foreground contribution at $(x, y)$).
- **Binary specialization:** When segmentation classifies pixels into Three-Valued Logic (certain background, uncertain boundary, certain foreground), $B^-(x, y), B^+(x, y) \in \{0, 1\}$ with $B^-(x, y) \le B^+(x, y)$:
  - $(B^-, B^+) = (0, 0)$: certified background,
  - $(B^-, B^+) = (1, 1)$: certified foreground,
  - $(B^-, B^+) = (0, 1)$: uncertain pixel.
- **Per-pixel uncertainty width:**

  $$w(x, y) = B^+(x, y) - B^-(x, y) \in [0, 1].$$

- **Uncertain pixel set:**

  $$U = \bigl\{(x, y) \in \Omega \;\big|\; B^-(x, y) < B^+(x, y)\bigr\} = \bigl\{(x, y) \in \Omega \;\big|\; w(x, y) > 0\bigr\}.$$

- **Admissible realization space:** Any scalar field $B: \Omega \to [0, 1]$ satisfying pointwise containment is an admissible realization:

  $$\mathcal{B}(B^-, B^+) = \bigl\{B: \Omega \to [0, 1] \;\big|\; B^-(x, y) \le B(x, y) \le B^+(x, y)\;\;\forall (x, y) \in \Omega\bigr\}.$$

  Notice that the binary realization subset $\mathcal{B}_{\text{bin}}(B^-, B^+) = \mathcal{B}(B^-, B^+) \cap \{0, 1\}^\Omega$ is non-empty whenever $B^-(x, y) \in \{0, 1\}$ and $B^+(x, y) \in \{0, 1\}$, and every binary realization satisfies $\mathcal{B}_{\text{bin}}(B^-, B^+) \subseteq \mathcal{B}(B^-, B^+)$. Consequently, any interval bound proven sound over $\mathcal{B}(B^-, B^+)$ is simultaneously sound over all binary masks in $\mathcal{B}_{\text{bin}}(B^-, B^+)$.

### 1.3 Segmentation Envelope Properties & Refinement Partial Order

Given a polarity-normalized foreground score field $s(x, y) \in [0, 1]$, nominal threshold $\tau \in (0, 1)$, and local uncertainty half-band $\delta(x, y) \ge 0$ (accounting for intensity transition width, local gradient magnitude, or noise standard deviation), a deterministic uncertainty-aware segmentation operator constructs $[B^-(x, y), B^+(x, y)]$ such that:

1. **Order validity:** $0 \le B^-(x, y) \le B^+(x, y) \le 1$ for all $(x, y) \in \Omega$ (e.g., hard dual-thresholding $B^- = \mathbb{I}[s \ge \tau + \delta]$, $B^+ = \mathbb{I}[s \ge \tau - \delta]$, or clamped piecewise-linear soft ramps around $\tau \pm \delta$).
2. **Zero-uncertainty limit:** When $\delta(x, y) = 0$ everywhere (or after complete refinement), $B^-(x, y) = B^+(x, y) = B(x, y)$, yielding $U = \emptyset$ and $\mathcal{B}(B^-, B^+) = \{B\}$.
3. **Refinement partial order ($\sqsubseteq$):** An updated pair $[\tilde{B}^-, \tilde{B}^+]$ is a *valid refinement* of $[B^-, B^+]$, written $[\tilde{B}^-, \tilde{B}^+] \sqsubseteq [B^-, B^+]$, if and only if

   $$B^-(x, y) \le \tilde{B}^-(x, y) \le \tilde{B}^+(x, y) \le B^+(x, y) \qquad \forall (x, y) \in \Omega,$$

   which implies $\mathcal{B}(\tilde{B}^-, \tilde{B}^+) \subseteq \mathcal{B}(B^-, B^+)$ and $\tilde{w}(x, y) \le w(x, y)$ everywhere.

---

## 2. Bounded Raw & Central Moments

### 2.1 Exact Interval Arithmetic Operators

Let $\mathbb{IR} = \{[a^-, a^+] \subset \mathbb{R} \mid a^- \le a^+\}$ denote the set of closed real intervals. To prevent invalid naive min/max substitution into non-monotonic multivariate formulas, all UBAMA derivations compose the following exact elementary interval operators:

1. **Addition & Subtraction:**

   $$[a^-, a^+] \oplus [b^-, b^+] = [a^- + b^-,\; a^+ + b^+], \qquad [a^-, a^+] \ominus [b^-, b^+] = [a^- - b^+,\; a^+ - b^-].$$

2. **Scalar Multiplication ($\lambda \in \mathbb{R}$):**

   $$\lambda \odot [a^-, a^+] = \begin{cases} [\lambda a^-,\; \lambda a^+], & \lambda \ge 0, \\ [\lambda a^+,\; \lambda a^-], & \lambda < 0. \end{cases}$$

3. **General Interval Multiplication:**

   $$[a^-, a^+] \otimes [b^-, b^+] = \bigl[\min(a^- b^-, a^- b^+, a^+ b^-, a^+ b^+),\; \max(a^- b^-, a^- b^+, a^+ b^-, a^+ b^+)\bigr].$$

4. **Sign-Split Multiplication by a Non-Negative Interval ($0 \le b^- \le b^+$):**
   When multiplying a signed interval $[a^-, a^+]$ by a non-negative factor $[b^-, b^+]$ (such as $[B^-, B^+]$ or $M_{00}^\gamma$), 4-way branching reduces exactly to two sign tests:

   $$[a^-, a^+] \otimes_+ [b^-, b^+] = \bigl[\underline{p},\; \overline{p}\bigr], \quad \underline{p} = \begin{cases} a^- b^-, & a^- \ge 0, \\ a^- b^+, & a^- < 0, \end{cases} \quad \overline{p} = \begin{cases} a^+ b^+, & a^+ \ge 0, \\ a^+ b^-, & a^+ < 0. \end{cases}$$

5. **Division by a Strictly Positive Interval ($0 < b^- \le b^+$):**

   $$[a^-, a^+] \oslash_+ [b^-, b^+] = \bigl[\underline{q},\; \overline{q}\bigr], \quad \underline{q} = \begin{cases} a^- / b^+, & a^- \ge 0, \\ a^- / b^-, & a^- < 0, \end{cases} \quad \overline{q} = \begin{cases} a^+ / b^-, & a^+ \ge 0, \\ a^+ / b^+, & a^+ < 0. \end{cases}$$

6. **Exact Unary Squaring & Cubing (Avoiding Self-Multiplication Overestimation):**
   Treating $u^2$ as $[a^-, a^+] \otimes [a^-, a^+]$ falsely yields negative lower bound $a^- a^+ < 0$ whenever $a^- < 0 < a^+$. The exact unary square and cube operators are:

   $$\operatorname{sq}([a^-, a^+]) = [a^-, a^+]^2 = \begin{cases} [(a^-)^2,\; (a^+)^2], & a^- \ge 0, \\ [(a^+)^2,\; (a^-)^2], & a^+ \le 0, \\ \bigl[0,\; \max\bigl((a^-)^2, (a^+)^2\bigr)\bigr], & a^- < 0 < a^+, \end{cases}$$

   $$\operatorname{cube}([a^-, a^+]) = [a^-, a^+]^3 = \bigl[(a^-)^3,\; (a^+)^3\bigr].$$

By the **Fundamental Theorem of Interval Arithmetic**, each elementary operator above is *sound* and *inclusion-isotonic*: if $A' \subseteq A$ and $B' \subseteq B$, then $A' \star B' \subseteq A \star B$.

### 2.2 Exact Raw Moment Bounds ($M_{pq}^-, M_{pq}^+$)

For moment orders $p, q \in \mathbb{Z}_{\ge 0}$ with $p + q \le 3$ (the 10 moment pairs $(0,0), (1,0), (0,1), (2,0), (1,1), (0,2), (3,0), (2,1), (1,2), (0,3)$), the raw geometric moment of a realization $B \in \mathcal{B}(B^-, B^+)$ is

$$M_{pq}(B) = \sum_{(x, y) \in \Omega} x^p y^q B(x, y)$$

(adopting the standard convention $0^0 \equiv 1$).

#### Proposition 2.1 (Exact Attainability of Raw Moment Bounds)
For all $(p, q) \in \mathbb{Z}_{\ge 0}^2$ with $p + q \le 3$ on the non-negative grid $\Omega$:

$$M_{pq}^- = \min_{B \in \mathcal{B}(B^-, B^+)} M_{pq}(B) = \sum_{(x, y) \in \Omega} x^p y^q B^-(x, y), \qquad M_{pq}^+ = \max_{B \in \mathcal{B}(B^-, B^+)} M_{pq}(B) = \sum_{(x, y) \in \Omega} x^p y^q B^+(x, y).$$

*Proof.* Because $x \ge 0$ and $y \ge 0$ for every $(x, y) \in \Omega$, every monomial weight satisfies $x^p y^q \ge 0$. For any $B \in \mathcal{B}(B^-, B^+)$, multiplying $0 \le B^-(x, y) \le B(x, y) \le B^+(x, y)$ by $x^p y^q \ge 0$ and summing over $\Omega$ yields $M_{pq}^- \le M_{pq}(B) \le M_{pq}^+$. Furthermore, since $B^- \in \mathcal{B}(B^-, B^+)$ and $B^+ \in \mathcal{B}(B^-, B^+)$ are themselves admissible realizations, $M_{pq}(B^-) = M_{pq}^-$ and $M_{pq}(B^+) = M_{pq}^+$ are achieved simultaneously across all 10 orders $(p, q)$, and convexity of $\mathcal{B}(B^-, B^+)$ ensures $\{M_{pq}(B) \mid B \in \mathcal{B}(B^-, B^+)\} = [M_{pq}^-, M_{pq}^+]$ in the continuous model (and tight endpoint attainability in the binary model). $\blacksquare$

#### Strict Mass Degeneracy Guard ($M_{00}^- = 0$)
Centroid and scale-normalized moment expressions divide by $M_{00}(B)$ and $M_{00}(B)^{1 + (p+q)/2}$.

- **Well-posedness condition:** Strict positivity of the lower mass bound,

  $$M_{00}^- > \epsilon_{00} \qquad (\text{with numerical floor } \epsilon_{00} = 10^{-12}; \text{ in binary masks, } M_{00}^- \ge 1),$$

  guarantees $M_{00}(B) \ge M_{00}^- > 0$ for *every* realization $B \in \mathcal{B}(B^-, B^+)$.
- **Degenerate mass fallback ($M_{00}^- \le \epsilon_{00}$):** If $M_{00}^- = 0$ (or $M_{00}^- \le \epsilon_{00}$), then $B^-(x, y) \approx 0$ across $\Omega$, meaning the empty mask $B \equiv 0$ lies inside (or within numerical underflow of) $\mathcal{B}(B^-, B^+)$, leaving $\bar{x}(B)$ and $\eta_{pq}(B)$ unbounded/undefined over $\mathcal{B}(B^-, B^+)$.
  - In non-refining evaluation (`K_max = 0`, e.g., `UBAMA-V1`) or once the refinement budget is exhausted or $M_{00}^+ \le \epsilon_{00}$, the pipeline **must not** divide by $M_{00}^-$; it flags `is_degenerate = True` and immediately emits the safe rejection sentinel `REJECT` (Section 5.3).
  - During active adaptive refinement ($k < K_{\max}$ with $M_{00}^+ > \epsilon_{00}$), uncertain pixels in $U$ may be refined by maximum membership width $w(x, y)$ until $M_{00}^- > \epsilon_{00}$ is certified; if $M_{00}^- \le \epsilon_{00}$ persists at termination, output `REJECT`.

### 2.3 Bounded Centroid ($\bar{x}^\pm, \bar{y}^\pm$): Naive vs. Coupled Fractional-Programming Bounds

Assume $M_{00}^- > \epsilon_{00}$. For any realization $B \in \mathcal{B}(B^-, B^+)$, the centroid is

$$\bar{x}(B) = \frac{M_{10}(B)}{M_{00}(B)}, \qquad \bar{y}(B) = \frac{M_{01}(B)}{M_{00}(B)}.$$

#### 1. Decoupled (Naive Interval Division) Enclosure
Applying $\oslash_+$ directly to $[M_{10}^-, M_{10}^+]$ and $[M_{00}^-, M_{00}^+]$ (with $M_{10}^- \ge 0, M_{01}^- \ge 0$) gives:

$$\bar{x}_{\text{naive}}^- = \frac{M_{10}^-}{M_{00}^+}, \quad \bar{x}_{\text{naive}}^+ = \frac{M_{10}^+}{M_{00}^-}, \qquad \bar{y}_{\text{naive}}^- = \frac{M_{01}^-}{M_{00}^+}, \quad \bar{y}_{\text{naive}}^+ = \frac{M_{01}^+}{M_{00}^-}.$$

While sound ($\bar{x}(B) \in [\bar{x}_{\text{naive}}^-, \bar{x}_{\text{naive}}^+]$) and computable in $O(1)$ from four scalars, decoupled division suffers severely from the **interval dependency problem**: $B(x, y)$ appears in both numerator and denominator. Setting $B = B^+$ to maximize $M_{10}$ simultaneously forces $M_{00} = M_{00}^+$ rather than $M_{00}^-$. Indeed, $\bar{x}_{\text{naive}}^+$ can even exceed $W - 1$ despite $\bar{x}(B)$ being a convex average of coordinates in $[0, W - 1]$.

#### 2. Exact Coupled Fractional-Programming Bounds ($\bar{x}_{\text{fp}}^\pm, \bar{y}_{\text{fp}}^\pm$)
Write $B(x, y) = B^-(x, y) + \delta(x, y)$ with slack $0 \le \delta(x, y) \le w(x, y) = B^+(x, y) - B^-(x, y)$. Define the 1D column and row uncertainty capacities:

$$W_x = \sum_{y=0}^{H-1} w(x, y) \quad (x = 0, \dots, W - 1), \qquad H_y = \sum_{x=0}^{W-1} w(x, y) \quad (y = 0, \dots, H - 1).$$

Summing vertically by column slack $\Delta_x = \sum_{y=0}^{H-1} \delta(x, y) \in [0, W_x]$ reduces $\bar{x}(B)$ to a linear-fractional program:

$$\bar{x}(\Delta) = \frac{M_{10}^- + \sum_{x=0}^{W-1} x\,\Delta_x}{M_{00}^- + \sum_{x=0}^{W-1} \Delta_x}, \qquad \Delta_x \in [0, W_x].$$

Define the $W + 1$ left-prefix ratios ($t = 0, 1, \dots, W$) and right-suffix ratios ($s = 0, 1, \dots, W$):

$$\lambda_x^-(t) = \frac{M_{10}^- + \sum_{x=0}^{t-1} x\,W_x}{M_{00}^- + \sum_{x=0}^{t-1} W_x}, \qquad \lambda_x^+(s) = \frac{M_{10}^- + \sum_{x=s}^{W-1} x\,W_x}{M_{00}^- + \sum_{x=s}^{W-1} W_x},$$

and analogously along rows ($t, s \in \{0, 1, \dots, H\}$):

$$\lambda_y^-(t) = \frac{M_{01}^- + \sum_{y=0}^{t-1} y\,H_y}{M_{00}^- + \sum_{y=0}^{t-1} H_y}, \qquad \lambda_y^+(s) = \frac{M_{01}^- + \sum_{y=s}^{H-1} y\,H_y}{M_{00}^- + \sum_{y=s}^{H-1} H_y}.$$

#### Theorem 2.2 (Exactness of Coupled Fractional-Programming Centroid Bounds)
If $M_{00}^- > 0$, the exact minimum and maximum centroid coordinates over all $B \in \mathcal{B}(B^-, B^+)$ (and over $\mathcal{B}_{\text{bin}}(B^-, B^+)$ when $B^\pm \in \{0, 1\}$) are given in $O(W + H)$ time without sorting by:

$$\bar{x}^- = \min_{0 \le t \le W} \lambda_x^-(t), \quad \bar{x}^+ = \max_{0 \le s \le W} \lambda_x^+(s), \qquad \bar{y}^- = \min_{0 \le t \le H} \lambda_y^-(t), \quad \bar{y}^+ = \max_{0 \le s \le H} \lambda_y^+(s),$$

and satisfy domination (strict whenever $U$ spans positive coordinates) over naive interval division:

$$0 \le \bar{x}_{\text{naive}}^- \le \bar{x}^- \le \bar{x}(B) \le \bar{x}^+ \le \min(W - 1,\; \bar{x}_{\text{naive}}^+).$$

*Proof.* Every split index $t \in \{0, \dots, W\}$ corresponds to the admissible step-realization $B^{(t,-)}(x, y) = B^+(x, y)$ for $x < t$ and $B^-(x, y)$ for $x \ge t$, achieving $\bar{x}(B^{(t,-)}) = \lambda_x^-(t)$; hence $\inf_{B \in \mathcal{B}} \bar{x}(B) \le \min_t \lambda_x^-(t)$. Conversely, let $\lambda^* = \inf_{B \in \mathcal{B}} \bar{x}(B) \in [0, W - 1]$. Since the denominator $M_{00}(\Delta) \ge M_{00}^- > 0$ is strictly positive, Dinkelbach's fractional-programming equivalence gives $\bar{x}(\Delta) \ge \lambda^* \iff J(\Delta; \lambda^*) := (M_{10}^- - \lambda^* M_{00}^-) + \sum_{x=0}^{W-1} (x - \lambda^*) \Delta_x \ge 0$ for all $\Delta \in \prod_x [0, W_x]$, with $\min_{\Delta} J(\Delta; \lambda^*) = 0$. Because $J$ is separable and linear in each $\Delta_x \in [0, W_x]$, its minimum is attained by setting $\Delta_x = W_x$ for all $x < \lambda^*$ (negative coefficient) and $\Delta_x = 0$ for all $x \ge \lambda^*$ (non-negative coefficient). Choosing $t = \lceil \lambda^* \rceil \in \{0, \dots, W\}$ sets $\Delta_x = W_x \iff x < t$, giving $0 = \min_{\Delta} J(\Delta; \lambda^*) = \bigl(M_{10}^- + \sum_{x=0}^{t-1} x W_x\bigr) - \lambda^* \bigl(M_{00}^- + \sum_{x=0}^{t-1} W_x\bigr)$, so $\lambda^* = \lambda_x^-(t) \ge \min_{0 \le r \le W} \lambda_x^-(r)$. The proof for $\bar{x}^+$ (setting $\Delta_x = W_x$ for $x \ge s$ where $x - \lambda \ge 0$) and for $\bar{y}^\pm$ is identical. Because every realization satisfies $M_{10}(B) \in [M_{10}^-, M_{10}^+]$ and $M_{00}(B) \in [M_{00}^-, M_{00}^+]$, the extreme realizations $B^{(t,-)}, B^{(s,+)} \in \mathcal{B}$ obey $\bar{x}_{\text{naive}}^- \le \lambda_x^-(t)$ and $\lambda_x^+(s) \le \bar{x}_{\text{naive}}^+$. $\blacksquare$

> **Implementation Note for `#8`:** Because $W_x$ and $H_y$ are 1D arrays of lengths $W$ and $H$ (requiring only $4(W + H)$ bytes in single precision, e.g., $2.24\text{ KB}$ at $240 \times 320$), updating $W_{x_0}$ and $H_{y_0}$ on a single-pixel refinement takes $O(1)$ time, and recomputing exact $[\bar{x}^-, \bar{x}^+], [\bar{y}^-, \bar{y}^+]$ requires only a 1D prefix/suffix scan of $W + H$ elements (reducing centroid interval width by $>90\%$ on typical boundary uncertainty bands compared with naive division).

### 2.4 Bounded Central Moments ($\mu_{pq}^-, \mu_{pq}^+$) for $p + q \in \{2, 3\}$

For a realization $B \in \mathcal{B}(B^-, B^+)$ with $M_{00}^- > \epsilon_{00}$, the central moments of orders $p + q \in \{2, 3\}$ are

$$\mu_{pq}(B) = \sum_{(x, y) \in \Omega} \bigl(x - \bar{x}(B)\bigr)^p \bigl(y - \bar{y}(B)\bigr)^q B(x, y),$$

covering the seven moments $\mu_{20}, \mu_{02}, \mu_{11}, \mu_{30}, \mu_{03}, \mu_{21}, \mu_{12}$ (note $\mu_{00} = M_{00}$ and $\mu_{10} = \mu_{01} \equiv 0$).

#### Why Unshifted Raw-Moment Expansion Fails (Interval Dependency Problem)
In classical point arithmetic, $\mu_{20} = M_{20} - \bar{x} M_{10}$ and $\mu_{30} = M_{30} - 3\bar{x} M_{20} + 2\bar{x}^2 M_{10}$. However, evaluating $[M_{20}^-, M_{20}^+] \ominus ([\bar{x}^-, \bar{x}^+] \otimes [M_{10}^-, M_{10}^+])$ directly in interval arithmetic treats $M_{20}$ and $M_{10}$ as independent variables, subtracting the upper bound of $\bar{x} M_{10}$ (corresponding to $B^+$) from the lower bound of $M_{20}$ (corresponding to $B^-$). For an object localized near coordinate $x_c$, this introduces spurious translation-dependent cancellation width scaling as $O(x_c^2 |U|)$ for second-order moments and $O(x_c^3 |U|)$ for third-order moments—often exceeding the true central moment by $10^2\times$ to $10^6\times$.

UBAMA eliminates this dependency blow-up via two sound, translation-invariant enclosures:

#### Enclosure A: Direct Pixel-Level Centered Interval Summation
Given $[\bar{x}^-, \bar{x}^+]$ and $[\bar{y}^-, \bar{y}^+]$ from Theorem 2.2, every realization $B \in \mathcal{B}(B^-, B^+)$ satisfies

$$x - \bar{x}(B) \in \Delta_x(x) := [x - \bar{x}^+,\; x - \bar{x}^-], \qquad y - \bar{y}(B) \in \Delta_y(y) := [y - \bar{y}^+,\; y - \bar{y}^-].$$

Define the coordinate-power intervals using the exact unary power operators of Section 2.1:

$$\Delta_x^{(2)}(x) = \operatorname{sq}\bigl(\Delta_x(x)\bigr) \subseteq [0, \infty), \qquad \Delta_y^{(2)}(y) = \operatorname{sq}\bigl(\Delta_y(y)\bigr) \subseteq [0, \infty),$$

$$\Delta_x^{(3)}(x) = \operatorname{cube}\bigl(\Delta_x(x)\bigr), \qquad \Delta_y^{(3)}(y) = \operatorname{cube}\bigl(\Delta_y(y)\bigr),$$

and form the per-pixel kernel intervals $K_{pq}(x, y) = [k_{pq}^-(x, y),\; k_{pq}^+(x, y)]$:

$$K_{20}(x, y) = \Delta_x^{(2)}(x), \qquad K_{02}(x, y) = \Delta_y^{(2)}(y), \qquad K_{11}(x, y) = \Delta_x(x) \otimes \Delta_y(y),$$

$$K_{30}(x, y) = \Delta_x^{(3)}(x), \qquad K_{03}(x, y) = \Delta_y^{(3)}(y),$$

$$K_{21}(x, y) = \Delta_y(y) \otimes_+ \Delta_x^{(2)}(x), \qquad K_{12}(x, y) = \Delta_x(x) \otimes_+ \Delta_y^{(2)}(y).$$

Multiplying each kernel interval by the non-negative pixel membership $[B^-(x, y), B^+(x, y)]$ via $\otimes_+$ and summing over $\Omega$ yields the sound pixel-level enclosure $I_{\text{pix}}(\mu_{pq}) = [\mu_{pq}^{\text{pix},-},\; \mu_{pq}^{\text{pix},+}]$:

$$[\mu_{pq}^{\text{pix},-},\; \mu_{pq}^{\text{pix},+}] = \bigoplus_{(x, y) \in \Omega} \Bigl(K_{pq}(x, y) \otimes_+ [B^-(x, y),\; B^+(x, y)]\Bigr).$$

Because $\Delta_x^{(2)}(x) \ge 0$, $\Delta_y^{(2)}(y) \ge 0$, and $B^-(x, y) \ge 0$, this guarantees $\mu_{20}^{\text{pix},-} \ge 0$ and $\mu_{02}^{\text{pix},-} \ge 0$.

#### Enclosure B: Reference-Shifted Central-Basis Enclosure ($O(1)$ Incrementally Updatable & Interior-Exact)
Notice that Enclosure A still widens interior certain pixels ($B^- = B^+ = 1$) by $O(R(\bar{x}^+ - \bar{x}^-))$ because $\bar{x} \in [\bar{x}^-, \bar{x}^+]$ is decoupled across pixels, and requires an $O(HW)$ full-frame scan whenever $[\bar{x}^-, \bar{x}^+]$ shrinks. Both limitations are resolved simultaneously by expanding around a **fixed frame reference point** $(x_{\text{ref}}, y_{\text{ref}}) \in \mathbb{R}^2$, initialized once at step $k = 0$ as the initial centroid midpoint:

$$x_{\text{ref}} = \frac{\bar{x}_0^- + \bar{x}_0^+}{2}, \qquad y_{\text{ref}} = \frac{\bar{y}_0^- + \bar{y}_0^+}{2}.$$

Define shifted coordinates $\tilde{x} = x - x_{\text{ref}}$ and $\tilde{y} = y - y_{\text{ref}}$, with deterministic constants $c_{pq}(x, y) = \tilde{x}^p \tilde{y}^q$. For any realization $B \in \mathcal{B}(B^-, B^+)$, the reference-shifted moment $\widetilde{M}_{pq}(B) = \sum_{(x,y)\in\Omega} c_{pq}(x, y) B(x, y)$ is a **purely linear functional** of independent variables $B(x, y) \in [B^-(x, y), B^+(x, y)]$, so its exact minimum and maximum over $\mathcal{B}(B^-, B^+)$ are achieved pixelwise by sign selection:

$$\widetilde{M}_{pq}^- = \sum_{(x, y) \in \Omega} \Bigl(\max\bigl(c_{pq}(x, y), 0\bigr)\, B^-(x, y) + \min\bigl(c_{pq}(x, y), 0\bigr)\, B^+(x, y)\Bigr),$$

$$\widetilde{M}_{pq}^+ = \sum_{(x, y) \in \Omega} \Bigl(\max\bigl(c_{pq}(x, y), 0\bigr)\, B^+(x, y) + \min\bigl(c_{pq}(x, y), 0\bigr)\, B^-(x, y)\Bigr).$$

Note that certain interior pixels ($B^- = B^+$) contribute **zero** uncertainty width to $[\widetilde{M}_{pq}^-, \widetilde{M}_{pq}^+]$. Now let $\delta_{\bar{x}}(B) = \bar{x}(B) - x_{\text{ref}}$ and $\delta_{\bar{y}}(B) = \bar{y}(B) - y_{\text{ref}}$. Because $\widetilde{M}_{10}(B) = \sum (x - x_{\text{ref}}) B = M_{10}(B) - x_{\text{ref}} M_{00}(B) = \delta_{\bar{x}}(B) M_{00}(B)$ and $\widetilde{M}_{01}(B) = \delta_{\bar{y}}(B) M_{00}(B)$, binomial expansion of $(x - \bar{x})^p (y - \bar{y})^q = (\tilde{x} - \delta_{\bar{x}})^p (\tilde{y} - \delta_{\bar{y}})^q$ yields exact algebraic identities in which all first-order cross terms in $(\mu_{20}, \mu_{02}, \mu_{11})$ cancel identically:

$$\begin{aligned}
\mu_{20}(B) &= \widetilde{M}_{20}(B) - \delta_{\bar{x}}(B)^2 M_{00}(B), \\
\mu_{02}(B) &= \widetilde{M}_{02}(B) - \delta_{\bar{y}}(B)^2 M_{00}(B), \\
\mu_{11}(B) &= \widetilde{M}_{11}(B) - \delta_{\bar{x}}(B)\,\delta_{\bar{y}}(B)\,M_{00}(B), \\
\mu_{30}(B) &= \widetilde{M}_{30}(B) - 3\,\delta_{\bar{x}}(B)\,\widetilde{M}_{20}(B) + 2\,\delta_{\bar{x}}(B)^3 M_{00}(B), \\
\mu_{03}(B) &= \widetilde{M}_{03}(B) - 3\,\delta_{\bar{y}}(B)\,\widetilde{M}_{02}(B) + 2\,\delta_{\bar{y}}(B)^3 M_{00}(B), \\
\mu_{21}(B) &= \widetilde{M}_{21}(B) - 2\,\delta_{\bar{x}}(B)\,\widetilde{M}_{11}(B) - \delta_{\bar{y}}(B)\,\widetilde{M}_{20}(B) + 2\,\delta_{\bar{x}}(B)^2 \delta_{\bar{y}}(B)\,M_{00}(B), \\
\mu_{12}(B) &= \widetilde{M}_{12}(B) - 2\,\delta_{\bar{y}}(B)\,\widetilde{M}_{11}(B) - \delta_{\bar{x}}(B)\,\widetilde{M}_{02}(B) + 2\,\delta_{\bar{x}}(B)\,\delta_{\bar{y}}(B)^2 M_{00}(B).
\end{aligned}$$

Let $\Delta_{\bar{x}} = [\bar{x}^- - x_{\text{ref}},\; \bar{x}^+ - x_{\text{ref}}]$, $\Delta_{\bar{y}} = [\bar{y}^- - y_{\text{ref}},\; \bar{y}^+ - y_{\text{ref}}]$, $\mathbf{M}_{00} = [M_{00}^-, M_{00}^+]$, and $\widetilde{\mathbf{M}}_{pq} = [\widetilde{M}_{pq}^-, \widetilde{M}_{pq}^+]$. Evaluating the seven identities above with the interval operators of Section 2.1—and clamping **both** endpoints of $\mu_{20}$ and $\mu_{02}$ to preserve non-negativity and interval validity under finite-precision rounding ($\mu_{20}^- \leftarrow \max(0, \mu_{20}^-),\; \mu_{20}^+ \leftarrow \max(\mu_{20}^-, \mu_{20}^+)$ and $\mu_{02}^- \leftarrow \max(0, \mu_{02}^-),\; \mu_{02}^+ \leftarrow \max(\mu_{02}^-, \mu_{02}^+)$, preventing inverted $[0, -\epsilon_{\text{fp}}]$ intervals on collinear masks)—defines the sound reference-shifted enclosure $I_{\text{ref}}(\mu_{pq}) = [\mu_{pq}^{\text{ref},-},\; \mu_{pq}^{\text{ref},+}]$:

$$\begin{aligned}
I_{\text{ref}}(\mu_{20}) &= \bigl(\widetilde{\mathbf{M}}_{20} \ominus \bigl(\operatorname{sq}(\Delta_{\bar{x}}) \otimes_+ \mathbf{M}_{00}\bigr)\bigr) \cap [0, \infty), \\
I_{\text{ref}}(\mu_{02}) &= \bigl(\widetilde{\mathbf{M}}_{02} \ominus \bigl(\operatorname{sq}(\Delta_{\bar{y}}) \otimes_+ \mathbf{M}_{00}\bigr)\bigr) \cap [0, \infty), \\
I_{\text{ref}}(\mu_{11}) &= \widetilde{\mathbf{M}}_{11} \ominus \bigl((\Delta_{\bar{x}} \otimes \Delta_{\bar{y}}) \otimes_+ \mathbf{M}_{00}\bigr), \\
I_{\text{ref}}(\mu_{30}) &= \widetilde{\mathbf{M}}_{30} \ominus \bigl(3 \odot (\Delta_{\bar{x}} \otimes \widetilde{\mathbf{M}}_{20})\bigr) \oplus \bigl(2 \odot (\operatorname{cube}(\Delta_{\bar{x}}) \otimes_+ \mathbf{M}_{00})\bigr), \\
I_{\text{ref}}(\mu_{03}) &= \widetilde{\mathbf{M}}_{03} \ominus \bigl(3 \odot (\Delta_{\bar{y}} \otimes \widetilde{\mathbf{M}}_{02})\bigr) \oplus \bigl(2 \odot (\operatorname{cube}(\Delta_{\bar{y}}) \otimes_+ \mathbf{M}_{00})\bigr), \\
I_{\text{ref}}(\mu_{21}) &= \widetilde{\mathbf{M}}_{21} \ominus \bigl(2 \odot (\Delta_{\bar{x}} \otimes \widetilde{\mathbf{M}}_{11})\bigr) \ominus (\Delta_{\bar{y}} \otimes \widetilde{\mathbf{M}}_{20}) \oplus \bigl(2 \odot \bigl((\Delta_{\bar{y}} \otimes_+ \operatorname{sq}(\Delta_{\bar{x}})) \otimes_+ \mathbf{M}_{00}\bigr)\bigr), \\
I_{\text{ref}}(\mu_{12}) &= \widetilde{\mathbf{M}}_{12} \ominus \bigl(2 \odot (\Delta_{\bar{y}} \otimes \widetilde{\mathbf{M}}_{11})\bigr) \ominus (\Delta_{\bar{x}} \otimes \widetilde{\mathbf{M}}_{02}) \oplus \bigl(2 \odot \bigl((\Delta_{\bar{x}} \otimes_+ \operatorname{sq}(\Delta_{\bar{y}})) \otimes_+ \mathbf{M}_{00}\bigr)\bigr).
\end{aligned}$$

#### Proposition 2.3 (Soundness, Translation Invariance, and Degeneracy Collapse of Central Moment Bounds)
For every $(p, q)$ with $p + q \in \{2, 3\}$ and every $B \in \mathcal{B}(B^-, B^+)$:
1. **Soundness of both enclosures and their intersection:** $\mu_{pq}(B) \in I_{\text{pix}}(\mu_{pq})$ and $\mu_{pq}(B) \in I_{\text{ref}}(\mu_{pq})$, hence $\mu_{pq}(B) \in I_{\text{ref}}(\mu_{pq}) \cap I_{\text{pix}}(\mu_{pq})$.
2. **Exact translation invariance:** Shifting the image mask by any integer offset $(t_x, t_y)$ shifts $\bar{x}^\pm$ and $x_{\text{ref}}$ identically by $(t_x, t_y)$, leaving $\Delta_x, \Delta_y, \Delta_{\bar{x}}, \Delta_{\bar{y}}, \widetilde{\mathbf{M}}_{pq}$, $I_{\text{pix}}(\mu_{pq})$, and $I_{\text{ref}}(\mu_{pq})$ completely invariant.
3. **Zero-uncertainty exactness:** When $U = \emptyset$ ($B^- = B^+ = B$), $\Delta_{\bar{x}} = [\bar{x} - x_{\text{ref}}, \bar{x} - x_{\text{ref}}]$, $\Delta_{\bar{y}} = [\bar{y} - y_{\text{ref}}, \bar{y} - y_{\text{ref}}]$, and every $\widetilde{\mathbf{M}}_{pq}$ collapses to $[\widetilde{M}_{pq}(B), \widetilde{M}_{pq}(B)]$, so both $I_{\text{ref}}(\mu_{pq})$ and $I_{\text{pix}}(\mu_{pq})$ collapse to the exact classical scalar $[\mu_{pq}(B), \mu_{pq}(B)]$ for *any* fixed $(x_{\text{ref}}, y_{\text{ref}})$.

> **Canonical Choice for Incremental Pipeline & Ablations (`#8`, `#10`, `#12`, `#14`):** $I_{\text{ref}}(\mu_{pq})$ with $(x_{\text{ref}}, y_{\text{ref}})$ fixed at frame initialization is locked as the **uniform default central-moment enclosure** across `UBAMA-V1`, `UBAMA-V2`, and `UBAMA-Full` (in `10_ubama_complete.py` and `12_ablation_study.py`), enabling $O(1)$ central-moment updates per refined pixel with zero full-frame rescans, strict inclusion-isotonic contraction across refinement iterations, and exact equivalence between `UBAMA-Full(K_max=0)` and `UBAMA-V1` ($I_{\text{ref}}(\mu_{pq}) \cap I_{\text{pix}}(\mu_{pq})$ may still be exposed as an optional standalone tightening mode outside progressive ablation comparisons).

### 2.5 Incremental Moment Updates ($O(1)$ per Resolved Pixel) & STM32H723ZGT6 Determinism

Suppose an uncertain pixel $(x_0, y_0) \in U$ is tightened from $[B^-(x_0, y_0), B^+(x_0, y_0)]$ to $[b^-, b^+] \subseteq [B^-(x_0, y_0), B^+(x_0, y_0)]$ (including full binary resolution $b^- = b^+ = b \in \{0, 1\}$). Define the membership deltas:

$$\delta^- = b^- - B^-(x_0, y_0) \ge 0, \qquad \delta^+ = b^+ - B^+(x_0, y_0) \le 0.$$

1. **Exact $O(1)$ Raw Moment Update ($0 \le p + q \le 3$):**
   Because only the single term $(x_0, y_0)$ changes in Proposition 2.1,

   $$\Delta M_{pq}^- = x_0^p y_0^q \bigl(b^- - B^-(x_0, y_0)\bigr) = x_0^p y_0^q\,\delta^-, \qquad \Delta M_{pq}^+ = x_0^p y_0^q \bigl(b^+ - B^+(x_0, y_0)\bigr) = x_0^p y_0^q\,\delta^+,$$

   $$\bigl(M_{pq}^-\bigr)_{\text{new}} = M_{pq}^- + \Delta M_{pq}^-, \qquad \bigl(M_{pq}^+\bigr)_{\text{new}} = \max\!\bigl(\bigl(M_{pq}^-\bigr)_{\text{new}},\; M_{pq}^+ + \Delta M_{pq}^+\bigr).$$

2. **Exact $O(1)$ Coupled-Marginal & Reference-Shifted Central-Basis Update:**
   With fixed $(x_{\text{ref}}, y_{\text{ref}})$, let $\Delta w = \delta^+ - \delta^- \le 0$, $\tilde{x}_0 = x_0 - x_{\text{ref}}$, $\tilde{y}_0 = y_0 - y_{\text{ref}}$, and $c_{pq}(x_0, y_0) = \tilde{x}_0^p \tilde{y}_0^q$ for $p + q \in \{2, 3\}$:

   $$\bigl(W_{x_0}\bigr)_{\text{new}} = \max(0,\; W_{x_0} + \Delta w), \qquad \bigl(H_{y_0}\bigr)_{\text{new}} = \max(0,\; H_{y_0} + \Delta w),$$

   $$\Delta \widetilde{M}_{pq}^- = \begin{cases} c_{pq}(x_0, y_0)\,\delta^-, & c_{pq}(x_0, y_0) \ge 0, \\ c_{pq}(x_0, y_0)\,\delta^+, & c_{pq}(x_0, y_0) < 0, \end{cases} \qquad \Delta \widetilde{M}_{pq}^+ = \begin{cases} c_{pq}(x_0, y_0)\,\delta^+, & c_{pq}(x_0, y_0) \ge 0, \\ c_{pq}(x_0, y_0)\,\delta^-, & c_{pq}(x_0, y_0) < 0, \end{cases}$$

   $$\bigl(\widetilde{M}_{pq}^-\bigr)_{\text{new}} = \widetilde{M}_{pq}^- + \Delta \widetilde{M}_{pq}^-, \qquad \bigl(\widetilde{M}_{pq}^+\bigr)_{\text{new}} = \max\!\bigl(\bigl(\widetilde{M}_{pq}^-\bigr)_{\text{new}},\; \widetilde{M}_{pq}^+ + \Delta \widetilde{M}_{pq}^+\bigr).$$

   **Finite-precision crossover guard:** Clamping $W_{x_0} \leftarrow \max(0, W_{x_0})$, $H_{y_0} \leftarrow \max(0, H_{y_0})$, $M_{pq}^+ \leftarrow \max(M_{pq}^-, M_{pq}^+)$, and $\widetilde{M}_{pq}^+ \leftarrow \max(\widetilde{M}_{pq}^-, \widetilde{M}_{pq}^+)$ after pixel/region accumulation prevents separate upward/downward floating-point summation drift from producing negative marginals or inverted intervals ($a^- > a^+$) as $U_t \to \emptyset$ in both IEEE-754 `float64` and Phase 2 STM32H723ZGT6 `float32`. For a multi-pixel region $R \subseteq \Omega$, these updates accumulate linearly over $(x_0, y_0) \in R \cap U$ in $O(|R \cap U|)$ time before clamping and re-evaluating $(\bar{x}^\pm, \bar{y}^\pm)$, $\mu_{pq}^\pm$, $\eta_{pq}^\pm$, $\phi_k^\pm$, and $D_j^\pm$ once per region step.

3. **Exact Per-Pixel Arithmetic Operation Counts (Phase 2 STM32H723ZGT6 Determinism):**

| Incremental Update Stage (per resolved pixel $(x_0, y_0)$) | Multiplies | Adds / Subs | Comparisons | Total FLOPs | Cortex-M7 FPU Instructions (with `VFMA`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Membership deltas ($\delta^-, \delta^+$) | $0$ | $2$ | $0$ | $2$ | $2$ (`VSUB`) |
| Raw monomials ($x_0^2, y_0^2, x_0 y_0, x_0^3, y_0^3, x_0^2 y_0, x_0 y_0^2$) | $7$ | $0$ | $0$ | $7$ | $7$ (`VMUL`) |
| All 10 raw-moment intervals $(M_{pq}^-, M_{pq}^+)$, $p+q \le 3$ | $18$ | $20$ | $0$ | $38$ | $2$ `VADD` + $18$ `VFMA` = $20$ |
| **Subtotal: All 10 Raw Moment Intervals** | **$25$** | **$22$** | **$0$** | **$47$** | **$29$** |
| Marginal slack update ($\Delta w$, $W_{x_0}$, $H_{y_0}$) | $0$ | $3$ | $0$ | $3$ | $3$ (`VSUB`/`VADD`) |
| Shifted coords & monomials ($\tilde{x}_0, \tilde{y}_0$, 7 terms $p+q \in \{2,3\}$) | $7$ | $2$ | $0$ | $9$ | $2$ `VSUB` + $7$ `VMUL` = $9$ |
| 7 shifted central-basis intervals $(\widetilde{M}_{pq}^-, \widetilde{M}_{pq}^+)$ | $14$ | $14$ | $5^*$ | $28$ | $5$ `VCMP` + $14$ `VFMA` |
| **Subtotal: Marginals + 7 Shifted Central-Basis Intervals** | **$21$** | **$19$** | **$5$** | **$40$** | **$26$ (+ $5$ `VCMP`)** |
| **Combined Full State Update (per resolved pixel)** | **$46$** | **$41$** | **$5$** | **$87$** | **$55$ (+ $5$ `VCMP`)** |

*\*Note:* $\tilde{x}_0^2 \ge 0$ and $\tilde{y}_0^2 \ge 0$ are unconditionally non-negative and require $0$ sign comparisons; only the $5$ signed monomials ($\tilde{x}_0 \tilde{y}_0, \tilde{x}_0^3, \tilde{y}_0^3, \tilde{x}_0^2 \tilde{y}_0, \tilde{x}_0 \tilde{y}_0^2$) test $c_{pq} \ge 0$. If unshifted moments of order $p + q \in \{2, 3\}$ are not separately queried during inner-loop refinement (maintaining only $M_{00}^\pm, M_{10}^\pm, M_{01}^\pm$, marginals, and $\widetilde{M}_{pq}^\pm$), the combined update drops to **$52$ FLOPs + $5$ comparisons** ($34$ FPU arithmetic instructions: $8$ for raw order $\le 1$ plus $26$ for marginals and shifted central basis, removing $7$ `VMUL` + $14$ `VFMA` = $21$ instructions from $55$) per resolved pixel.

---

## 3. Bounded Rotation-Invariant Descriptors

### 3.1 Bounded Scale-Normalized Central Moments ($\eta_{pq}^-, \eta_{pq}^+$)

Assume $M_{00}^- > \epsilon_{00}$. For $p + q \in \{2, 3\}$, the scale-normalized central moment of realization $B$ is

$$\eta_{pq}(B) = \frac{\mu_{pq}(B)}{M_{00}(B)^\gamma}, \qquad \gamma = 1 + \frac{p + q}{2} = \begin{cases} 2, & p + q = 2, \\ \tfrac{5}{2}, & p + q = 3. \end{cases}$$

Because $u \mapsto u^\gamma$ ($\gamma \in \{2, \tfrac{5}{2}\}$) is continuous and strictly increasing on $(0, \infty)$, the denominator lies in the strictly positive interval

$$[D_\gamma^-, D_\gamma^+] = \bigl[(M_{00}^-)^\gamma,\; (M_{00}^+)^\gamma\bigr], \qquad 0 < D_\gamma^- \le D_\gamma^+.$$

Applying the exact positive-divisor operator $\oslash_+$ of Section 2.1 to $[\mu_{pq}^-, \mu_{pq}^+]$ and $[D_\gamma^-, D_\gamma^+]$ handles purely positive, purely negative, and zero-crossing central-moment intervals without case gaps:

$$\eta_{pq}^- = \begin{cases} \dfrac{\mu_{pq}^-}{(M_{00}^+)^\gamma}, & \mu_{pq}^- \ge 0, \\[10pt] \dfrac{\mu_{pq}^-}{(M_{00}^-)^\gamma}, & \mu_{pq}^- < 0, \end{cases} \qquad \eta_{pq}^+ = \begin{cases} \dfrac{\mu_{pq}^+}{(M_{00}^-)^\gamma}, & \mu_{pq}^+ \ge 0, \\[10pt] \dfrac{\mu_{pq}^+}{(M_{00}^+)^\gamma}, & \mu_{pq}^+ < 0. \end{cases}$$

Specifically:
- **Non-negative intervals ($\mu_{20}, \mu_{02}$, where $0 \le \mu_{pq}^- \le \mu_{pq}^+$):** $[\eta_{pq}^-, \eta_{pq}^+] = \bigl[\mu_{pq}^- / (M_{00}^+)^2,\; \mu_{pq}^+ / (M_{00}^-)^2\bigr] \subseteq [0, \infty)$.
- **Purely negative intervals ($\mu_{pq}^- \le \mu_{pq}^+ < 0$):** $[\eta_{pq}^-, \eta_{pq}^+] = \bigl[\mu_{pq}^- / (M_{00}^-)^\gamma,\; \mu_{pq}^+ / (M_{00}^+)^\gamma\bigr] \subset (-\infty, 0)$.
- **Sign-crossing intervals ($\mu_{pq}^- < 0 < \mu_{pq}^+$):** Both negative and positive extremes are amplified by the smallest admissible mass $(M_{00}^-)^\gamma$, yielding $[\eta_{pq}^-, \eta_{pq}^+] = \bigl[\mu_{pq}^- / (M_{00}^-)^\gamma,\; \mu_{pq}^+ / (M_{00}^-)^\gamma\bigr]$ with $0 \in (\eta_{pq}^-, \eta_{pq}^+)$.

### 3.2 Bounded Hu Rotation-Invariant Combinations ($h_1^\pm \dots h_7^\pm$)

Let $\mathbf{E}_{pq} = [\eta_{pq}^-, \eta_{pq}^+]$ denote the bounded scale-normalized moment intervals for $p + q \in \{2, 3\}$. Define the five auxiliary linear-combination intervals:

$$\begin{aligned}
\mathbf{\Delta}_2 &= \mathbf{E}_{20} \ominus \mathbf{E}_{02} = [\eta_{20}^- - \eta_{02}^+,\; \eta_{20}^+ - \eta_{02}^-], \\
\mathbf{P} &= \mathbf{E}_{30} \ominus (3 \odot \mathbf{E}_{12}) = [\eta_{30}^- - 3\eta_{12}^+,\; \eta_{30}^+ - 3\eta_{12}^-], \\
\mathbf{Q} &= (3 \odot \mathbf{E}_{21}) \ominus \mathbf{E}_{03} = [3\eta_{21}^- - \eta_{03}^+,\; 3\eta_{21}^+ - \eta_{03}^-], \\
\mathbf{R} &= \mathbf{E}_{30} \oplus \mathbf{E}_{12} = [\eta_{30}^- + \eta_{12}^-,\; \eta_{30}^+ + \eta_{12}^+], \\
\mathbf{S} &= \mathbf{E}_{21} \oplus \mathbf{E}_{03} = [\eta_{21}^- + \eta_{03}^-,\; \eta_{21}^+ + \eta_{03}^+],
\end{aligned}$$

and the non-negative squared intervals $\mathbf{R}_2 = \operatorname{sq}(\mathbf{R}) \subseteq [0, \infty)$ and $\mathbf{S}_2 = \operatorname{sq}(\mathbf{S}) \subseteq [0, \infty)$, together with $\mathbf{T}_R = \mathbf{R}_2 \ominus (3 \odot \mathbf{S}_2)$ and $\mathbf{T}_S = (3 \odot \mathbf{R}_2) \ominus \mathbf{S}_2$.

Propagating intervals through Hu's seven orthogonal rotation-invariant polynomials via the exact operators $(\oplus, \ominus, \odot, \otimes, \operatorname{sq})$ yields $\mathbf{H}_k = [h_k^-, h_k^+]$ for $k = 1, \dots, 7$:

$$\begin{aligned}
\mathbf{H}_1 &= \mathbf{E}_{20} \oplus \mathbf{E}_{02}, \\
\mathbf{H}_2 &= \operatorname{sq}(\mathbf{\Delta}_2) \oplus \bigl(4 \odot \operatorname{sq}(\mathbf{E}_{11})\bigr), \\
\mathbf{H}_3 &= \operatorname{sq}(\mathbf{P}) \oplus \operatorname{sq}(\mathbf{Q}), \\
\mathbf{H}_4 &= \mathbf{R}_2 \oplus \mathbf{S}_2, \\
\mathbf{H}_5 &= \bigl((\mathbf{P} \otimes \mathbf{R}) \otimes \mathbf{T}_R\bigr) \oplus \bigl((\mathbf{Q} \otimes \mathbf{S}) \otimes \mathbf{T}_S\bigr), \\
\mathbf{H}_6 &= \bigl(\mathbf{\Delta}_2 \otimes (\mathbf{R}_2 \ominus \mathbf{S}_2)\bigr) \oplus \bigl(4 \odot \bigl(\mathbf{E}_{11} \otimes (\mathbf{R} \otimes \mathbf{S})\bigr)\bigr), \\
\mathbf{H}_7 &= \bigl((\mathbf{Q} \otimes \mathbf{R}) \otimes \mathbf{T}_R\bigr) \ominus \bigl((\mathbf{P} \otimes \mathbf{S}) \otimes \mathbf{T}_S\bigr).
\end{aligned}$$

- **Structural Non-Negativity:** Because $\mathbf{E}_{20}, \mathbf{E}_{02} \subseteq [0, \infty)$ and $\operatorname{sq}(\cdot) \subseteq [0, \infty)$, the interval bounds preserve physical non-negativity $h_1^-, h_2^-, h_3^-, h_4^- \ge 0$ unconditionally (unlike naive endpoint evaluation or $[a, b] \otimes [a, b]$).
- **Optional Reflection-Invariant Magnitude on $h_7$:** Because $h_7$ flips sign under mirror reflection, if reflection invariance (`abs_h7 = True`) is configured, replace $\mathbf{H}_7$ before log-scaling by the exact interval absolute value

  $$\operatorname{abs}([a^-, a^+]) = \begin{cases} [a^-, a^+], & a^- \ge 0, \\ [-a^+, -a^-], & a^+ \le 0, \\ \bigl[0,\; \max(-a^-, a^+)\bigr], & a^- < 0 < a^+. \end{cases}$$

### 3.3 Smooth Zero-Safe Log Feature Transform ($\phi_1^\pm \dots \phi_7^\pm$)

Raw Hu invariants span orders of magnitude from $\sim 10^{-1}$ ($h_1$) down to $\sim 10^{-12}$ ($h_5, h_7$). The classical point transform $-\operatorname{sign}(h)\log_{10}|h|$ is **unsuitable for interval analysis**:
1. It has a two-sided infinite discontinuity at $h = 0$ ($\lim_{h \to 0^\pm} [-\operatorname{sign}(h)\log_{10}|h|] = \mp \infty$, jumping between $-30$, $0$, and $+30$ even when clamped at $10^{-30}$).
2. It is **non-monotonic** across zero: on $(0, 1)$, $h_a < h_b \implies -\log_{10} h_a > -\log_{10} h_b > 0$, whereas at $h = 0$ it maps to $0$, causing any small symmetric zero-crossing interval $[-\delta, +\delta]$ around a symmetric shape ($h_3, h_5, h_7 \approx 0$) to blow up to extreme artificial bounds $[-30, +30]$.

UBAMA instead defines the **smooth zero-safe sign-preserving logarithmic transform** $\psi_\epsilon: \mathbb{R} \to \mathbb{R}$ with scale floor $\epsilon > 0$ (canonical default $\epsilon = 10^{-12}$):

$$\psi_\epsilon(h) = \operatorname{sign}(h)\,\log_{10}\!\left(1 + \frac{|h|}{\epsilon}\right) = \begin{cases} \log_{10}(1 + h/\epsilon), & h > 0, \\ 0, & h = 0, \\ -\log_{10}(1 - h/\epsilon), & h < 0. \end{cases}$$

#### Proposition 3.1 (Continuity, Strict Monotonicity, and Exact Interval Propagation of $\psi_\epsilon$)
For any $\epsilon > 0$:
1. $\psi_\epsilon \in C^1(\mathbb{R})$ is odd ($\psi_\epsilon(-h) = -\psi_\epsilon(h)$), satisfies $\psi_\epsilon(0) = 0$, and has strictly positive derivative everywhere on $\mathbb{R}$ (including at $h = 0$):

   $$\psi_\epsilon'(h) = \frac{1}{(\epsilon + |h|)\ln 10} > 0 \qquad \forall h \in \mathbb{R}.$$

2. For $|h| \gg \epsilon$, $\psi_\epsilon(h) \approx \operatorname{sign}(h)\bigl(\log_{10}|h| - \log_{10}\epsilon\bigr)$ compresses dynamic range logarithmically, while for $|h| \ll \epsilon$, $\psi_\epsilon(h) \approx \frac{h}{\epsilon \ln 10}$ behaves linearly without zero-crossing spikes.
3. Because $\psi_\epsilon$ is continuous and strictly increasing on $(-\infty, \infty)$, the **exact** image of any Hu interval $[h_k^-, h_k^+]$ is given directly by endpoint evaluation:

   $$[\phi_k^-, \phi_k^+] = \psi_\epsilon\bigl([h_k^-, h_k^+]\bigr) = \bigl[\psi_\epsilon(h_k^-),\; \psi_\epsilon(h_k^+)\bigr], \qquad k = 1, \dots, 7.$$

*Proof.* On $h > 0$, $\frac{d}{dh}\log_{10}(1 + h/\epsilon) = \frac{1}{(\epsilon + h)\ln 10}$; on $h < 0$, $\frac{d}{dh}[-\log_{10}(1 - h/\epsilon)] = \frac{1}{(\epsilon - h)\ln 10}$. Both one-sided limits and the difference quotient $\lim_{h \to 0} \psi_\epsilon(h)/h$ equal $\frac{1}{\epsilon \ln 10} > 0$. By the Intermediate Value Theorem and strict monotonicity, $\{\psi_\epsilon(h) \mid h \in [h_k^-, h_k^+]\} = [\psi_\epsilon(h_k^-), \psi_\epsilon(h_k^+)]$. $\blacksquare$

> **Implementation Note for `#9` (`07_ubama_invariant_features.py`):** Evaluate $\psi_\epsilon(h) = \operatorname{sign}(h)\,\operatorname{log1p}(|h|/\epsilon) / \ln 10$ (returning $0.0$ when $h = 0$) to avoid catastrophic floating-point cancellation in $1 + |h|/\epsilon$ for tiny $|h| \ll 10^{-16}\epsilon$.

---

## 4. Adaptive Region Selection & Cost Criterion

### 4.1 Local Refinement Operators & Sub-Interval Contraction Invariant

Partition $\Omega$ into a finite deterministic family of candidate regions $\mathcal{R} = \{R_1, \dots, R_L\}$ (either non-overlapping $s \times s$ spatial tiles such as $4 \times 4$ or $8 \times 8$ blocks, connected uncertain boundary segments, or singleton uncertain pixels $\{(x, y)\}_{(x, y) \in U}$).

At refinement iteration $k \ge 0$, applying a local high-precision refinement operator $\mathcal{T}_{\text{loc}}$ (e.g., local multi-scale gradient/adaptive-window thresholding or sub-region morphological boundary resolution) to the selected region $R_{k^*} \in \mathcal{R}$ proposes tightened bounds $[\hat{b}^-(x, y), \hat{b}^+(x, y)]$ for $(x, y) \in R_{k^*} \cap U_k$. To guarantee mathematical soundness regardless of operator heuristics, the updated pixel interval at step $k + 1$ is intersected (clamped) with the step-$k$ enclosure:

$$B_{k+1}^-(x, y) = \max\!\Bigl(B_k^-(x, y),\; \min\bigl(\hat{b}^-(x, y),\; B_k^+(x, y)\bigr)\Bigr),$$

$$B_{k+1}^+(x, y) = \min\!\Bigl(B_k^+(x, y),\; \max\bigl(\hat{b}^+(x, y),\; B_{k+1}^-(x, y)\bigr)\Bigr),$$

while all pixels $(x, y) \notin R_{k^*} \cap U_k$ remain unchanged. When $\mathcal{T}_{\text{loc}}$ resolves a binary-uncertain pixel $[0, 1]$ to $b \in \{0, 1\}$, this sets $B_{k+1}^-(x, y) = B_{k+1}^+(x, y) = b$ and removes $(x, y)$ from $U_{k+1}$.

#### Proposition 4.1 (Monotonic Contraction of Interval Enclosures Across Refinement Steps)
Under the clamped update rule above with fixed frame reference $(x_{\text{ref}}, y_{\text{ref}})$ (once $M_{00}^- > \epsilon_{00}$), $[B_{k+1}^-, B_{k+1}^+] \sqsubseteq [B_k^-, B_k^+]$ holds at every iteration $k$, and every downstream interval enclosure contracts monotonically:

$$[M_{pq, k+1}^-, M_{pq, k+1}^+] \subseteq [M_{pq, k}^-, M_{pq, k}^+], \qquad [\bar{x}_{k+1}^-, \bar{x}_{k+1}^+] \subseteq [\bar{x}_k^-, \bar{x}_k^+], \qquad [\bar{y}_{k+1}^-, \bar{y}_{k+1}^+] \subseteq [\bar{y}_k^-, \bar{y}_k^+],$$

$$[\mu_{pq, k+1}^-, \mu_{pq, k+1}^+] \subseteq [\mu_{pq, k}^-, \mu_{pq, k}^+], \qquad [\eta_{pq, k+1}^-, \eta_{pq, k+1}^+] \subseteq [\eta_{pq, k}^-, \eta_{pq, k}^+], \qquad [\phi_{m, k+1}^-, \phi_{m, k+1}^+] \subseteq [\phi_{m, k}^-, \phi_{m, k}^+],$$

implying non-increasing interval widths $w(I_{k+1}) \le w(I_k)$ for all moments and features at every refinement step.

*Proof.* Pointwise $B_k^- \le B_{k+1}^- \le B_{k+1}^+ \le B_k^+$ implies $\mathcal{B}(B_{k+1}^-, B_{k+1}^+) \subseteq \mathcal{B}(B_k^-, B_k^+)$. Because raw moments (Proposition 2.1), coupled fractional-programming centroids (Theorem 2.2), and fixed-reference shifted moments $\widetilde{\mathbf{M}}_{pq}$ (Section 2.4) are exact range images over $\mathcal{B}$, shrinking $\mathcal{B}$ shrinks all three intervals by subset inclusion. Every subsequent central-moment, normalized-moment, Hu-polynomial, and $\psi_\epsilon$ expression is a composition of inclusion-isotonic operators from Sections 2.1 and 3.3, preserving subset inclusion end-to-end. $\blacksquare$

#### $O(1)$ Running Monotonic Intersection Clamp (Finite-Precision Guarantee)
In IEEE-754 floating-point arithmetic (`float64` and Cortex-M7 `float32`), 1-ULP non-associativity in incremental prefix/suffix ratios can perturb $[\hat{L}_{t+1}, \hat{U}_{t+1}]$ slightly near zero, where the large slope $\psi_\epsilon'(0) = \frac{1}{\epsilon \ln 10}$ ($\approx 4.34 \times 10^{11}$ at $\epsilon = 10^{-12}$) would otherwise amplify a 1-ULP centroid jitter into a multi-unit expansion of $[\phi_{k, t+1}^-, \phi_{k, t+1}^+]$. Because $\mathcal{B}(B_{t+1}^-, B_{t+1}^+) \subseteq \mathcal{B}(B_t^-, B_t^+)$ holds analytically at every clamped refinement step, the prior step's interval $[L_t, U_t]$ is itself a **proven sound enclosure** for $\mathcal{B}(B_{t+1}^-, B_{t+1}^+)$. Therefore, on every post-initialization refinement step $t \to t + 1$ (with $M_{00,t}^- > \epsilon_{00}$), UBAMA applies the $O(1)$ running monotonic intersection clamp to $[\bar{x}^\pm, \bar{y}^\pm]$, $[\phi_k^\pm]_{k=1}^7$, and $[D_j^\pm]_{j \in \mathcal{C}}$:

$$L_{t+1} \leftarrow \min\bigl(U_t,\; \max(L_t, \hat{L}_{t+1})\bigr), \qquad U_{t+1} \leftarrow \max\bigl(L_{t+1},\; \min(U_t, \hat{U}_{t+1})\bigr).$$

Intersecting $[\hat{L}_{t+1}, \hat{U}_{t+1}]$ with $[L_t, U_t]$ preserves 100% mathematical soundness while guaranteeing bit-exact monotonic contraction ($[L_{t+1}, U_{t+1}] \subseteq [L_t, U_t]$) and strict Corollary 5.3 equivalence between `UBAMA-V2` and `UBAMA-Full` in finite precision.

### 4.2 Cost-Aware Moment-Sensitivity Priority Score

Not all uncertain pixels contribute equally to invariant-feature ambiguity: distant boundary pixels (polygon corners, star tips, occlusion edges) exert $O(\rho^2)$ and $O(\rho^3)$ leverage on second- and third-order central moments compared with near-centroid pixels.

Let $A_{\text{ref}} = \max\!\bigl(1,\; \tfrac{1}{2}(M_{00, t_0}^- + M_{00, t_0}^+)\bigr)$ denote the characteristic foreground area—anchored **once** alongside $(x_{\text{ref}}, y_{\text{ref}})$ at the first non-degenerate step $t_0$ ($M_{00, t_0}^- > \epsilon_{00}$) so untouched candidate tiles never require rescoring across iterations—and define the dimensionless squared radial leverage of pixel $(x, y)$ relative to $(x_{\text{ref}}, y_{\text{ref}})$:

$$\rho^2(x, y) = \frac{(x - x_{\text{ref}})^2 + (y - y_{\text{ref}})^2}{A_{\text{ref}}}.$$

*(Note: Because $\widetilde{M}_{20}^+ - \widetilde{M}_{20}^- + \widetilde{M}_{02}^+ - \widetilde{M}_{02}^- = A_{\text{ref}} \sum_{x,y} \rho^2(x, y) w(x, y)$, the quantity $\rho^2(x, y) w(x, y) / A_{\text{ref}}$ is proportional to pixel $(x, y)$'s exact sensitivity contribution to the first Hu invariant width $h_1^+ - h_1^-$, while $\rho^3(x, y) w(x, y) / A_{\text{ref}}$ bounds its isotropic third-order normalized moment sensitivity.)*

1. **Per-pixel moment-width sensitivity $\mathcal{I}(x, y)$:**
   For fixed order weights with **strict zeroth-order mass positivity $\alpha_0 > 0$** and $\alpha_2, \alpha_3 \ge 0$ (canonical default $(\alpha_0, \alpha_2, \alpha_3) = (1, 1, 1)$; square-root-free embedded Cortex-M7 option $(\alpha_0, \alpha_2, \alpha_3) = (1, 1, 0)$),

   $$\mathcal{I}(x, y) = w(x, y)\,\Bigl(\alpha_0 + \alpha_2\,\rho^2(x, y) + \alpha_3\,\bigl(\rho^2(x, y)\bigr)^{3/2}\Bigr), \qquad w(x, y) = B^+(x, y) - B^-(x, y).$$

   Because $\alpha_0 > 0$ and $\rho^2(x, y) \ge 0$, the radial weight factor satisfies $\alpha_0 + \alpha_2 \rho^2 + \alpha_3 (\rho^2)^{3/2} \ge \alpha_0 > 0$ everywhere on $\Omega$ (including when $(x, y) = (x_{\text{ref}}, y_{\text{ref}}) \in U$ has $\rho^2 = 0$, where pixel mass still perturbs $M_{00}^\gamma$). Hence $\mathcal{I}(x, y) \ge 0$, $\mathcal{I}(x, y) = 0 \iff (x, y) \notin U$ holds unconditionally, and $\mathcal{I}(x, y)$ is rotation- and scale-invariant.

2. **Region sensitivity & deterministic refinement cost $C(R)$:**
   For any candidate region $R \in \mathcal{R}$, its total expected uncertainty-reduction impact and computational evaluation cost are

   $$\mathcal{I}(R) = \sum_{(x, y) \in R} \mathcal{I}(x, y), \qquad C(R) = c_{\text{step}} + c_{\text{px}}\,|R_{\text{eval}}| > 0,$$

   where $c_{\text{step}} \ge 0$ is the per-region dispatch/re-evaluation overhead, $c_{\text{px}} > 0$ is the per-pixel refinement plus incremental-update cost, and $|R_{\text{eval}}| \ge 1$ is the number of pixels evaluated by $\mathcal{T}_{\text{loc}}$ in $R$ ($|R|$ for dense tile operators or $|R \cap U|$ for sparse pixelwise operators; for singleton pixel selection $R = \{(x, y)\}$, $C$ is constant across $U$ and $\mathcal{S}$ ranks pixels directly by $\mathcal{I}(x, y)$).

3. **Cost-aware priority score & deterministic tie-breaking:**

   $$\mathcal{S}(R) = \frac{\mathcal{I}(R)}{C(R)}.$$

   At step $k$, UBAMA selects among active regions $\{R \in \mathcal{R} \mid \mathcal{I}_k(R) > 0\}$ the region maximizing $\mathcal{S}_k(R)$:

   $$R_{k^*} = \arg\max_{R \in \mathcal{R},\; \mathcal{I}_k(R) > 0} \mathcal{S}_k(R).$$

   **Deterministic tie-breaking:** If multiple regions achieve identical priority (within tie tolerance $0$ in exact IEEE-754 / fixed-point order, or $|\mathcal{S}(R_a) - \mathcal{S}(R_b)| = 0$), ties are broken strictly by the smallest row-major linear pixel index $\min_{(x, y) \in R} (y \cdot W + x)$, ensuring bit-exact reproducibility across Python and bare-metal C.

### 4.3 Deterministic Stopping Budget ($K_{\max}$) & Phase 2 Footprint Guarantees

To ensure deterministic worst-case execution time (WCET) for real-time sorting on the Phase 2 **STM32H723ZGT6** (550 MHz Cortex-M7, 564 KB SRAM):
- Refinement executes for at most $K_{\max} \in \mathbb{Z}_{\ge 0}$ region steps per frame **and** at most $N_{\max} \in \mathbb{Z}_{\ge 0}$ refined uncertain pixels per frame (e.g., $K_{\max}$ singleton pixels with $N_{\max} = K_{\max}$, or $K_{\max}$ tiles of size $s \times s$ with $N_{\max} = K_{\max} s^2$). Whenever a selected multi-pixel region $R_{t^*}$ has more uncertain pixels than the remaining pixel budget ($N_{\max} - N_{\text{refined}} < |R_{t^*} \cap U_t|$), pixels in $R_{t^*} \cap U_t$ are refined in deterministic row-major order ($y \cdot W + x$) up to $N_{\max} - N_{\text{refined}}$ and the pixel budget is then marked exhausted.
- No dynamic memory allocation (`malloc`/unbounded lists) is required: $[B^-, B^+]$ (or packed 2-bit binary state `{00, 01, 11}` requiring only $2HW$ bits = $19.2\text{ KB}$ at $240 \times 320$), 1D marginals $W_x, H_y$, fixed tile score array $\mathcal{S}(R_1 \dots R_L)$, and the $17$ scalar moment intervals fit entirely in static SRAM buffers.
- Worst-case incremental refinement arithmetic per frame is strictly upper-bounded by $87\,N_{\max} + K_{\max}\,O(W + H + M)$ FLOPs, where $M$ is the number of shape classes.

---

## 5. Bound-Based Classification & Termination Rule

### 5.1 Hyper-Rectangular Feature Distance Bounds ($D_j^-, D_j^+$)

Let $\mathcal{C} = \{1, 2, \dots, M\}$ (or zero-indexed labels $\{0, \dots, M - 1\}$) denote the $M \ge 2$ target shape classes with trained prototype centroids $\{\mathbf{c}_j\}_{j \in \mathcal{C}} \subset \mathbb{R}^7$, where $\mathbf{c}_j = (c_{j,1}, \dots, c_{j,7})^\top$.

*(Shared Prototypes & Zero-Variance Standardization Contract: Across all progressive ablation variants `UBAMA-V0` through `UBAMA-Full`, prototypes $\{\mathbf{c}_j\}_{j \in \mathcal{C}}$ and optional per-feature training-set standardization parameters $(m_k, \sigma_k)$ are fitted identically on nominal `UBAMA-V0` point features from the training split. Whenever a feature has zero training variance—such as $h_7 \equiv 0$ on purely mirror-symmetric shape splits—its scale is floored to $\sigma_k \leftarrow 1$ so $\sigma_k > 0$ holds unconditionally. Standardized prototypes $\hat{c}_{j,k} = (c_{j,k} - m_k)/\sigma_k$ and standardized feature intervals $[\hat{\phi}_k^-, \hat{\phi}_k^+] = [(\phi_k^- - m_k)/\sigma_k,\; (\phi_k^+ - m_k)/\sigma_k]$ then apply a strictly increasing affine scaling that preserves hyper-rectangle soundness identically. In what follows, $(\boldsymbol{\phi}^\pm, \mathbf{c}_j)$ denotes the active comparison space.)*

At refinement iteration $t \in \{0, \dots, K_{\max}\}$, the feature interval vector defines an axis-aligned hyper-rectangle

$$\mathcal{H}_t = \prod_{k=1}^{7} [\phi_{k,t}^-,\; \phi_{k,t}^+] \subset \mathbb{R}^7.$$

For each class $j \in \mathcal{C}$ and feature coordinate $k \in \{1, \dots, 7\}$, define the 1D minimum and maximum coordinate deviations (dropping step subscript $t$ for readability):

$$d_{j,k}^- = \max\bigl(0,\; \phi_k^- - c_{j,k},\; c_{j,k} - \phi_k^+\bigr), \qquad d_{j,k}^+ = \max\bigl(|c_{j,k} - \phi_k^-|,\; |c_{j,k} - \phi_k^+|\bigr),$$

and the lower and upper squared Euclidean distance bounds:

$$D_j^- = \sum_{k=1}^{7} (d_{j,k}^-)^2, \qquad D_j^+ = \sum_{k=1}^{7} (d_{j,k}^+)^2.$$

#### Lemma 5.1 (Exactness of Hyper-Rectangle Prototype Distance Bounds)
For every class $j \in \mathcal{C}$:

$$D_j^- = \min_{\boldsymbol{\phi} \in \mathcal{H}_t} \|\boldsymbol{\phi} - \mathbf{c}_j\|_2^2, \qquad D_j^+ = \max_{\boldsymbol{\phi} \in \mathcal{H}_t} \|\boldsymbol{\phi} - \mathbf{c}_j\|_2^2.$$

Consequently, for every realization $B \in \mathcal{B}(B_t^-, B_t^+)$ (when $M_{00,t}^- > \epsilon_{00}$), $D_j^- \le \|\boldsymbol{\phi}(B) - \mathbf{c}_j\|_2^2 \le D_j^+$.

*Proof.* Because $\mathcal{H}_t$ is a Cartesian product of independent intervals and $\|\boldsymbol{\phi} - \mathbf{c}_j\|_2^2 = \sum_{k=1}^7 (\phi_k - c_{j,k})^2$ is additively separable across $k$, the 7D minimum and maximum decompose into the sum of 1D minima and maxima of $g_k(\phi_k) = (\phi_k - c_{j,k})^2$ over $[\phi_k^-, \phi_k^+]$. On $[\phi_k^-, \phi_k^+]$, the convex quadratic $g_k$ attains its global minimum at the projection $\phi_k^* = \min\bigl(\phi_k^+, \max(\phi_k^-, c_{j,k})\bigr)$, whose distance to $c_{j,k}$ is $0$ if $c_{j,k} \in [\phi_k^-, \phi_k^+]$, $\phi_k^- - c_{j,k}$ if $c_{j,k} < \phi_k^-$, and $c_{j,k} - \phi_k^+$ if $c_{j,k} > \phi_k^+$, matching $d_{j,k}^-$ in all cases. By convexity of $g_k$, its maximum on $[\phi_k^-, \phi_k^+]$ is attained at an endpoint $\{\phi_k^-, \phi_k^+\}$, matching $(d_{j,k}^+)^2$. Soundness of Sections 2–3 guarantees $\boldsymbol{\phi}(B) \in \mathcal{H}_t$ for all $B \in \mathcal{B}(B_t^-, B_t^+)$. $\blacksquare$

### 5.2 Certifiable Early-Exit Theorem & Ablation Invariance

#### Theorem 5.2 (Certifiable Early-Exit Guarantee)
Suppose at step $t \in \{0, \dots, K_{\max}\}$ that $M_{00,t}^- > \epsilon_{00}$ and there exists a candidate class $c \in \mathcal{C}$ satisfying the strict interval-separation inequality

$$D_c^+ < \min_{j \in \mathcal{C},\; j \neq c} D_j^-.$$

Then:
1. **Universal Realization Invariance:** *Every* admissible realization $B \in \mathcal{B}(B_t^-, B_t^+)$ classifies uniquely to class $c$ under nearest-prototype Euclidean classification:

   $$\|\boldsymbol{\phi}(B) - \mathbf{c}_c\|_2^2 < \|\boldsymbol{\phi}(B) - \mathbf{c}_j\|_2^2 \qquad \forall j \in \mathcal{C} \setminus \{c\},\;\; \forall B \in \mathcal{B}(B_t^-, B_t^+).$$

2. **Certificate Uniqueness:** At most one class $c \in \mathcal{C}$ can satisfy $D_c^+ < \min_{j \neq c} D_j^-$; specifically, only $c = \arg\min_{j \in \mathcal{C}} D_j^+$ need be tested against $\min_{j \neq c} D_j^-$.

*Proof.* (1) Fix any $B \in \mathcal{B}(B_t^-, B_t^+)$ and any $j \neq c$. By Lemma 5.1,

$$\|\boldsymbol{\phi}(B) - \mathbf{c}_c\|_2^2 \le D_c^+ < \min_{r \neq c} D_r^- \le D_j^- \le \|\boldsymbol{\phi}(B) - \mathbf{c}_j\|_2^2,$$

so $c$ strictly dominates every rival prototype for $B$. (2) Suppose $c_1 \neq c_2$ both satisfied the inequality; then $D_{c_1}^- \le D_{c_1}^+ < D_{c_2}^- \le D_{c_2}^+ < D_{c_1}^-$, a contradiction. Furthermore, if $c$ satisfies the inequality, then for every $j \neq c$, $D_c^+ < D_j^- \le D_j^+$, so $c$ is uniquely $\arg\min_{j \in \mathcal{C}} D_j^+$. $\blacksquare$

#### Corollary 5.3 (Exact Decision Equivalence Between Full-Budget Refinement and Early-Exit Termination)
Under the monotonic contraction setup of Proposition 4.1, for any step $T \ge t$, $D_{c,T}^+ \le D_{c,t}^+$ and $D_{j,T}^- \ge D_{j,t}^-$. Therefore, if `UBAMA-Full` terminates early at step $t < K_{\max}$ with certified label $c$, executing all remaining steps up to $K_{\max}$ without early exit (`UBAMA-V2`) is guaranteed to satisfy $D_{c,K_{\max}}^+ < \min_{j \neq c} D_{j,K_{\max}}^-$ and emit the **exact same label $c$** (and if no step $t \le K_{\max}$ satisfies Theorem 5.2, both emit `REJECT`). Early exit thus preserves $100\%$ identical classification and rejection outcomes while strictly reducing refinement work.

### 5.3 Safe Rejection Rule & Complete UBAMA Decision Loop

To integrate cleanly with selective-classification reporting in `phase1_python/src/metrics.py` (`compute_classification_metrics`), UBAMA requires a **non-`None` rejection sentinel** `REJECT` (canonically `-1` when class labels are non-negative integers `0 .. M-1`, or `"REJECT"` when class labels are strings; never `None`, because `reject_label=None` disables selective rejection accounting in `metrics.py`).

At each step $t = 0, 1, \dots, K_{\max}$:

1. **Degenerate Mass Check:**
   - If $M_{00,t}^- \le \epsilon_{00}$:
     - If $t < K_{\max}$, refined pixel count $N_{\text{refined}} < N_{\max}$, $U_t \neq \emptyset$, **and** $M_{00,t}^+ > \epsilon_{00}$, select the highest-width uncertain region ($\alpha_0 = 1, \alpha_2 = \alpha_3 = 0$, pure mass-recovery priority $\mathcal{I}(x, y) = w_t(x, y)$), refine up to $N_{\max} - N_{\text{refined}}$ uncertain pixels in row-major order, update $M_{00}^\pm, M_{10}^\pm, M_{01}^\pm$ **and** marginals $W_x, H_y$ (plus unshifted $M_{pq}^\pm$ for $p + q \in \{2, 3\}$ if tracked) with Section 2.5 clamping, and advance $t \leftarrow t + 1$—initializing $(x_{\text{ref}}, y_{\text{ref}})$, $A_{\text{ref}}$, and $\widetilde{\mathbf{M}}_{pq}$ on the first step $t_0$ where $M_{00,t_0}^- > \epsilon_{00}$ (or initializing $W_x, H_y$ directly from $[B_{t_0}^-, B_{t_0}^+]$ at $t_0$ before Theorem 2.2).
     - Otherwise ($t = K_{\max}$, $N_{\text{refined}} \ge N_{\max}$, $U_t = \emptyset$, or $M_{00,t}^+ \le \epsilon_{00}$), terminate and return `REJECT`.
2. **Interval Moment, Feature & Distance Evaluation:**
   - Given $M_{00,t}^- > \epsilon_{00}$, evaluate coupled centroid bounds $[\bar{x}_t^-, \bar{x}_t^+], [\bar{y}_t^-, \bar{y}_t^+]$ (Theorem 2.2), central-moment bounds $[\mu_{pq,t}^-, \mu_{pq,t}^+]$ via $I_{\text{ref}}$ (Section 2.4), scale-normalized bounds $[\eta_{pq,t}^-, \eta_{pq,t}^+]$ (Section 3.1), Hu bounds $[h_{k,t}^-, h_{k,t}^+]$ (Section 3.2), smooth-log bounds $[\phi_{k,t}^-, \phi_{k,t}^+]$ (Section 3.3), and prototype distance bounds $[D_{j,t}^-, D_{j,t}^+]$ (Section 5.1), applying the $O(1)$ running monotonic intersection clamp of Section 4.1 against step $t - 1$ whenever $t > t_0$ ($M_{00, t-1}^- > \epsilon_{00}$).
3. **Early-Exit Certificate Check (enabled in `UBAMA-V1` at $t = 0$, in `UBAMA-Full` for all $0 \le t \le K_{\max}$, and in `UBAMA-V2` whenever the Step 4 termination predicate holds—not solely when $t = K_{\max}$):**
   - Let $\text{is\_terminal} \equiv \bigl(t = K_{\max}\bigr) \lor \bigl(N_{\text{refined}} \ge N_{\max}\bigr) \lor \bigl(U_t = \emptyset\bigr) \lor \bigl(\neg \exists R \in \mathcal{R}: \mathcal{I}_t(R) > 0\bigr)$.
   - When active (`UBAMA-V1`, `UBAMA-Full`, or `UBAMA-V2` with $\text{is\_terminal} = \text{True}$), let $c = \arg\min_{j \in \mathcal{C}} D_{j,t}^+$ (ties broken by smallest class index) and $D_{\text{rival}}^- = \min_{j \neq c} D_{j,t}^-$; if $D_{c,t}^+ < D_{\text{rival}}^-$, **return certified class $c$**.
4. **Termination / Safe Rejection Rule:**
   - If $\text{is\_terminal}$ holds ($t = K_{\max}$, refined pixel count $N_{\text{refined}} \ge N_{\max}$, $U_t = \emptyset$, or no active region satisfies $\mathcal{I}_t(R) > 0$):
     - Note that when $U_t = \emptyset$ and $M_{00,t}^- > \epsilon_{00}$, all intervals have collapsed to exact points ($D_{j,t}^- = D_{j,t}^+ = \|\boldsymbol{\phi} - \mathbf{c}_j\|_2^2$), so Step 3 already certified $c$ (including in `UBAMA-V2`) unless two or more prototypes tie at the exact minimum distance ($D_{c,t}^+ = D_{\text{rival}}^-$).
     - Because ambiguity remains uncertified within the deterministic budget, **return `REJECT`**.
5. **Adaptive Refinement Step ($\neg\text{is\_terminal}$, so $t < K_{\max}$, $N_{\text{refined}} < N_{\max}$, and $\exists R \in \mathcal{R}$ with $\mathcal{I}_t(R) > 0$):**
   - Select $R_{t^*} = \arg\max_{R \in \mathcal{R},\, \mathcal{I}_t(R) > 0} \mathcal{S}_t(R)$ with row-major tie-breaking (Section 4.2), apply clamped local refinement (Section 4.1) to the pixels of $R_{t^*} \cap U_t$ (truncated in deterministic row-major order to $N_{\max} - N_{\text{refined}}$ pixels if $|R_{t^*} \cap U_t| > N_{\max} - N_{\text{refined}}$), execute $O(1)$-per-pixel clamped incremental moment updates (Section 2.5), increment $N_{\text{refined}}$, and advance $t \leftarrow t + 1$.

### 5.4 Numerical Fuzz-Test Soundness Contract (Mandatory for Issues `#8`–`#12`)

Every implementation module (`06_ubama_bounded_moments.py` through `10_ubama_complete.py`) must pass automated `pytest` numerical fuzz tests satisfying the following four formal invariants:

1. **Universal Realization Containment ($N \ge 500$ Realizations):**
   For representative bounded masks $[B^-, B^+]$ with $M_{00}^- > \epsilon_{00}$ (spanning clean, rotated, noisy, off-center, symmetric zero-crossing, binary $B^\pm \in \{0, 1\}$, and continuous soft $B^\pm \in [0, 1]$ test cases), draw $N \ge 500$ deterministic pseudo-random realizations $B^{(n)} \in \mathcal{B}(B^-, B^+)$ ($n = 1, \dots, N$), mixing independent continuous draws $B^{(n)}(x, y) \sim \mathrm{Uniform}\bigl(B^-(x, y), B^+(x, y)\bigr)$ and extremal binary vertex draws $B^{(n)}(x, y) \in \{B^-(x, y), B^+(x, y)\}$. For **100% of realizations** ($0$ violations permitted), every true scalar quantity $v(B^{(n)}) \in \{M_{pq}, \bar{x}, \bar{y}, \mu_{pq}, \eta_{pq}, h_k, \phi_k, D_j\}$ must lie inside its computed interval $[L, U]$ up to IEEE-754 `float64` tolerance $\tau = 10^{-12}$:

   $$L - \tau_{\text{eff}} \le v\bigl(B^{(n)}\bigr) \le U + \tau_{\text{eff}},$$

   where the effective tolerance is

   $$\tau_{\text{eff}}(\mu_{pq}) = 10^{-12} \cdot \max\Bigl(1,\; |L|,\; |U|,\; M_{00}^+ \cdot \bigl(\max(W, H)\bigr)^{p+q}\Bigr) \qquad \text{for unnormalized central moments } \mu_{pq}\; (p + q \in \{2, 3\}),$$

   $$\tau_{\text{eff}}(L, U) = 10^{-12} \cdot \max(1,\; |L|,\; |U|) \qquad \text{for } M_{pq},\; \bar{x},\; \bar{y},\; \eta_{pq},\; h_k,\; \phi_k,\; D_j.$$

   *(Note: For normalized/dimensionless quantities $\bar{x}, \bar{y}, \eta_{pq}, h_k, \phi_k, D_j$, $\tau_{\text{eff}}(L, U)$ enforces a strict relative/absolute tolerance of $10^{-12}$, whereas including the dimensional scale $M_{00}^+ \cdot (\max(W, H))^{p+q}$ in $\tau_{\text{eff}}(\mu_{pq})$ accounts for floating-point centroid-subtraction ULP residuals $\sim \varepsilon_{\text{mach}} \bar{x} \mu_{02}$ when odd or mixed central moments of symmetric/collinear off-origin shapes cancel analytically to $[L, U] = [0, 0]$.)*

2. **Zero-Uncertainty Degeneracy Exactness ($B^- = B^+$):**
   Whenever $B^-(x, y) = B^+(x, y) = B(x, y)$ everywhere ($U = \emptyset$, $M_{00} > \epsilon_{00}$), every computed interval $[L, U]$ must collapse to the exact classical scalar $v(B)$ with $|L - v(B)| \le \tau_{\text{eff}}$ and $|U - v(B)| \le \tau_{\text{eff}}$.

3. **Incremental Update Equivalence & Monotonic Contraction (`#8`, `#10`):**
   Across any sequence of valid clamped pixel/region refinements $[B_0^-, B_0^+] \sqsupseteq [B_1^-, B_1^+] \sqsupseteq \dots \sqsupseteq [B_T^-, B_T^+]$, incrementally maintained moments and downstream bounds (with fixed $(x_{\text{ref}}, y_{\text{ref}})$ and Section 4.1's $O(1)$ running monotonic intersection clamp) must match full-frame recomputation within $\tau_{\text{eff}}$ at every step $t$ and satisfy $L_{t+1} \ge L_t - \tau_{\text{eff}}$ and $U_{t+1} \le U_t + \tau_{\text{eff}}$ (with exact bit-level $L_{t+1} \ge L_t$ and $U_{t+1} \le U_t$ on clamped $[\bar{x}^\pm, \bar{y}^\pm]$, $[\phi_k^\pm]$, and $[D_j^\pm]$).

4. **Certified Early-Exit Soundness (`#11`, `#12`):**
   Whenever the classifier emits a non-`REJECT` class $c$ via Theorem 5.2 on $[B_t^-, B_t^+]$, **100% of $N \ge 500$ random realizations** $B^{(n)} \in \mathcal{B}(B_t^-, B_t^+)$ must satisfy $\arg\min_{j \in \mathcal{C}} \|\boldsymbol{\phi}(B^{(n)}) - \mathbf{c}_j\|_2^2 = c$.
