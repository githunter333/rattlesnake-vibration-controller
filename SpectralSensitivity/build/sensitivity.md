---
title: "MIMO Random Control: Spectral Density Sensitivity to FRF Errors and Cross-Term Selection"
subtitle: "Forward and inverse sensitivities, independent drives, buzz and nearly independent drive rescaling, drive-limited fitting, and choosing the cross terms of Syy for square and tall systems"
date: "16 November 2026"
abstract: |
  At each frequency line a MIMO random controller computes the drive spectral density matrix $S_{xx} = H^{+} S_{yy} H^{+H}$ from an estimated FRF matrix $H$ and a target $S_{yy}$ whose diagonal is specified and whose cross terms must be chosen. This report derives the sensitivities of the diagonals of $S_{yy}$ (forward) and $S_{xx}$ (inverse) to the magnitude and phase of each FRF entry. It uses them, with numerical tests on a strongly coupled 3 × 3 modal model, to examine how the cross terms should be chosen.

  With independent drives, FRF phase errors have no effect on the control diagonals, and a magnitude error passes through with a weight between 0 and 2. Once the drives are coupled, as any control update with specified cross terms makes them, phase errors re-enter through $H^{+}$ and grow with cond($H$). Sum rules show that common errors are benign and differential errors are amplified: at cond 99, a 1° phase error in one entry changes a drive PSD by about 3 dB.

  Changing the ratios of the buzz diagonals requires coupled drives. The drive power has a floor set by the scale factors and grows with cond($H$): about 8 times the buzz drive at a moderately conditioned line (cond 15) and 185,000 times at a lightly damped resonance (cond 4100). Smallwood's nearly independent drive bears the same cost; it is immune to response-channel phase errors but not to drive-side errors. Under a drive limit, leaving the cross terms free and fitting the diagonals with a linear relative residual under-drives rather than over-tests.

  On a square plant with drive to spare the cross terms decide only the drive; on a tall or drive-limited plant they also set the diagonal error. With more controls than drives the pseudo-inverse fits the target cross terms too, so zero cross terms under-drive by about $10\log_{10}(M/N)$ dB, and the drive should be optimized on the diagonal error directly. The reachable diagonals form a convex cone, and reaching a point inside it costs drive that grows with conditioning; Section 12 draws both. With $N$ drives any $N$ controls can be set freely, so the limits of a tall plant appear only in groups of more than $N$ controls and are best pictured by channel and frequency. In an example with 6 controls and 3 drives, the best any law can do is about 3 dB worst-channel error below 100 Hz, although the counting argument allows a match, and a dual certificate identifies the channels in conflict. A law that optimizes the linear diagonal error reaches this floor at most lines, but where the channels conflict it under-tests one channel by 3 to 6 dB more, because its error measure will not over-test. The choice of error measure decides which channels absorb an unavoidable shortfall: dB suits reporting, and the linear relative measure suits commanding the drive.

  The recommended procedure has two stages: a model-based solve per line, which sets the drive's cross terms and coherence, and measurement-based feedback by diagonal congruence, which corrects the levels without inverting $H$. The feedback keeps the drive shape the solve chose, so the solve is repeated after an FRF update, at a level step, or when the feedback stalls.

  Drive-path FRF errors set how deeply a mode can be suppressed when the drive is computed once from the FRF: the residual modal amplitude is about 0.76 times the rms drive-path error, so about 7.5° or 1.1 dB per path gives the roughly −20 dB that suppression appears to reach in practice. A final section sets out, without simulation, how to keep the diagonal errors low when nonlinear distortion at high level leaves the FRF describing half or less of the response: close the loop on measured diagonals, re-identify with H1 at test level, specify the diagonals only, prefer under-driving, and identify the lines held up by distortion.
---

# 1. Problem and notation

An M × N frequency response function matrix $H$ (M control locations, N excitations) relates the excitation spectral density matrix $S_{xx}$ (N × N) to the response spectral density matrix $S_{yy}$ (M × M) at each frequency line:

$$S_{yy} = H\,S_{xx}\,H^{H}$$

The control step runs this relationship backwards. Given a full specification of $S_{yy}$ and the current FRF estimate, the drive is computed from

$$S_{xx} = G\,S_{yy}\,G^{H}, \qquad G = H^{+}$$

where $H^{+}$ is the (condition-limited) pseudo-inverse. The diagonal terms of both matrices are of primary concern. This note gives the sensitivity of

- the diagonal of $S_{yy}$ to each FRF element $H_{pq}$ (the **forward** problem), and
- the diagonal of $S_{xx}$ to each FRF element $H_{pq}$ (the **inverse**, or control, problem),

expressed as derivatives with respect to the real part, imaginary part, magnitude and phase of $H_{pq}$. Sections 4 and 5 specialize the forward result to independent drives ($S_{xx}$ diagonal): first the diagonal terms, where the result becomes particularly simple, then the coherence and phase of the cross terms. Section 6 asks what drive is needed to rescale the diagonals achieved in a buzz test, Section 7 relates that to Smallwood's nearly independent drive algorithm, and Section 8 evaluates a drive-limited least-squares rescale. Section 12 treats systems with more controls than drives, where the target cross terms become a lever on the diagonal error, and pictures which diagonals a plant can reach and at what drive cost; Section 13 gives general guidance on choosing the cross terms, Section 14 examines how deeply a mode can be suppressed, and Section 15 sets out how to keep the diagonal errors low when nonlinear distortion at high test levels leaves the FRF describing only part of the response.

Notation: $\overline{z}$ is the complex conjugate, $\delta_{ip}$ is the Kronecker delta, and for $H_{pq} = r\,e^{j\varphi}$ the **log-magnitude derivative** $r\,\partial/\partial r = \partial/\partial \ln|H_{pq}|$ gives the change per unit fractional change in $|H_{pq}|$. Complex derivatives are Wirtinger derivatives, treating $H_{pq}$ and $\overline{H_{pq}}$ as independent; because the diagonal terms are real, every real-variable derivative follows from them. Both devices are explained in Section 1.2. Box 1 explains the index conventions and how to read the sums.

::: {.box custom-style="Box Text"}
**Box 1. Reading the index notation**

**Position, not letter.** In any matrix entry the first subscript is the row and the second is the column. $H_{iq}$ is row $i$, column $q$; $H_{qi}$ would be a different entry. The letters follow a convention that tells you what each slot holds:

| Letters | Meaning | Where they appear |
|---|---|---|
| $i$, $k$ | response (control) channels | row index of $H$; row and column of $S_{yy}$ |
| $q$, $r$ | drive channels | column index of $H$; row and column of $S_{xx}$ |
| $p$ | the row of $H$ being perturbed | $\partial/\partial H_{pq}$ |
| $j$ | a drive channel in the inverse problem | $S_{xx}(j,j)$; row $j$ of $G = H^{+}$ |

So $H_{iq}$ reads "the FRF from drive $q$ to response $i$". A transpose swaps the slots: $(H^{H})_{qi} = \overline{H_{iq}}$ is the same FRF with the drive now in the row. Likewise $G = H^{+}$ is N × M, so $G_{jp}$ is drive $j$, response $p$, the reverse of $H$.

**Fixed and running indices.** An index that appears on the left of an equation is fixed; an index that appears only under $\sum$ runs over its range. For each matrix, check which slot the running index occupies: in the column slot the sum walks along a row, in the row slot it walks down a column. One running index gives a list of terms; two give a grid.

**One running index.** With independent drives,

$$S_{yy}(i,i) = \sum_{q=1}^{N} s_q\,|H_{iq}|^{2}$$

$i$ is fixed (one response) and $q$ runs in the column slot, so the sum walks along row $i$ of $H$, weighting the power of each FRF by the level of its drive. For row 1 of a 3 × 3 system with $|H_{11}|, |H_{12}|, |H_{13}| = 2,\ 1,\ 0.5$ and $s = 1,\ 4,\ 2$, the terms are $4 + 4 + 0.5 = 8.5$. The relative sensitivities of Section 4 are twice each term's share of the total, $R = 0.94,\ 0.94,\ 0.12$, which sum to 2.

**Two running indices.** For a general drive,

$$S_{yy}(i,i) = \sum_{q}\sum_{r} H_{iq}\,S_{xx}(q,r)\,\overline{H_{ir}}$$

Both $q$ and $r$ walk along row $i$, filling an N × N grid with one term for each entry of $S_{xx}$. For $i = 1$ and N = 3:
$$\begin{bmatrix}
H_{11}S_{xx}(1,1)\overline{H_{11}}\quad & H_{11}S_{xx}(1,2)\overline{H_{12}}\quad & H_{11}S_{xx}(1,3)\overline{H_{13}}\\
H_{12}S_{xx}(2,1)\overline{H_{11}}\quad & H_{12}S_{xx}(2,2)\overline{H_{12}}\quad & H_{12}S_{xx}(2,3)\overline{H_{13}}\\
H_{13}S_{xx}(3,1)\overline{H_{11}}\quad & H_{13}S_{xx}(3,2)\overline{H_{12}}\quad & H_{13}S_{xx}(3,3)\overline{H_{13}}
\end{bmatrix}$$

The grid is itself Hermitian: because $S_{xx}$ is Hermitian ($S_{xx}(r,q)$ is the conjugate of $S_{xx}(q,r)$), the term at $(r,q)$ is the complex conjugate of the term at $(q,r)$. Its diagonal entries are therefore real, and each mirror pair of off-diagonal entries adds to twice its real part, so the imaginary parts cancel and $S_{yy}(i,i)$ is real:

$$S_{yy}(i,i) = \sum_{q} S_{xx}(q,q)\,|H_{iq}|^{2} \;+\; 2\sum_{q<r} \operatorname{Re}\bigl[H_{iq}\,S_{xx}(q,r)\,\overline{H_{ir}}\bigr]$$

The diagonal of the grid ($q = r$) gives the terms $S_{xx}(q,q)\,|H_{iq}|^{2}$, the same form as the independent-drive sum with $s_q = S_{xx}(q,q)$. The off-diagonal terms are interference between drives and depend on phase; they can be positive or negative (two nearly out-of-phase drives can almost cancel at a response), although the total cannot go below zero because $S_{xx}$ is positive semidefinite. Independent drives set them to zero, which is why phase drops out in Section 4.

**Matching check.** In a matrix product the summed (inner) indices must be of the same kind. In $H S_{xx} H^{H}$ the column (drive) index of $H$ meets the row (drive) index of $S_{xx}$, and the column of $S_{xx}$ meets the row of $H^{H}$, again a drive. A sum that pairs a response slot with a drive slot signals an error.

**The Kronecker delta.** $\delta_{ip}$ is 1 when $i = p$ and 0 otherwise; it is a switch. It arises from the basic rule $\partial H_{ab}/\partial H_{pq} = \delta_{ap}\,\delta_{bq}$ (an entry's derivative with respect to itself is 1, and with respect to any other entry 0). In Section 2, $\partial S_{yy}(i,i)/\partial H_{pq} = \delta_{ip}\,\overline{g_{iq}}$ says that only row $i$ of $H$ affects $S_{yy}(i,i)$. Collected over all $p, q$ for $i = 1$, the derivatives form

$$\left[\frac{\partial S_{yy}(1,1)}{\partial H_{pq}}\right]_{p,q} = \begin{bmatrix} \overline{g_{11}}\; & \;\overline{g_{12}}\; & \;\overline{g_{13}}\\ 0 & 0 & 0\\ 0 & 0 & 0 \end{bmatrix}$$

An error in another row changes a different response, and the cross terms that involve it, but not $S_{yy}(1,1)$.
:::

## 1.1 The amplitude view, $Y = H X$

The same relationships can be written for Fourier amplitudes at a frequency line. Writing the drive as a mixture of independent unit random sources $\xi$,

$$X = L\,\xi,\quad E[\xi\,\xi^{H}] = I \quad\Rightarrow\quad S_{xx} = L L^{H}, \qquad Y = H L\,\xi, \quad S_{yy} = (HL)(HL)^{H}$$

This is how drives are actually synthesized: a Cholesky or eigen-factor of $S_{xx}$ multiplied by random-phase noise. Each column of $L$ is one coherent drive pattern and the corresponding column of $HL$ is the response pattern it produces, so

$$S_{yy}(i,i) = \sum_{k} \bigl|(HL)_{ik}\bigr|^{2}$$

Each diagonal term is a sum of *powers* over the independent sources; within one source the drives add as complex *amplitudes*. Several results in this report are most easily seen this way:

- **Phase insensitivity with independent drives (Section 4).** Independent drives mean diagonal $L$: each source is a single drive, contributions from different drives add in power, nothing interferes, and FRF phase drops out of the diagonal. Coupled drives add as amplitudes within a source, so they interfere and phase matters.
- **Fragility at ill-conditioned lines (Sections 3, 6 and 7).** Changing the response pattern near a resonance requires several drives to nearly cancel along the dominant mode, and near-cancellation is very sensitive to phase and gain errors. In amplitude form the controller computes the drive from its FRF estimate, $X = H^{-1} Y$ for a square system. If the estimate is in error by $\delta H$, the drive it computes is

  $$\hat X = (H + \delta H)^{-1} Y \approx X - H^{-1}\,\delta H\,X, \qquad \delta X = -H^{-1}\,\delta H\,X$$

  Read it in two steps: $\delta H\,X$ is the response error the FRF error causes with the current drive, of the size of the FRF error times the drive; $H^{-1}$ converts that into a drive correction and amplifies it by up to $1/\sigma_{\min}$. Taking norms,

  $$\frac{\lVert \delta X \rVert}{\lVert X \rVert} \le \operatorname{cond}(H)\,\frac{\lVert \delta H \rVert}{\lVert H \rVert}$$

  The response suffers too: the true plant receives $\hat X$, so the response is $H\hat X \approx Y - \delta H\,X$, an error proportional to $\lVert X \rVert$. When the target pattern opposes the dominant mode, $\lVert X \rVert \gg \lVert Y \rVert$ (large, nearly cancelling drives), and a small fractional error in the cancellation leaves a large fractional error in $Y$.

  *Example* (cond($H$) = 202):

  $$H = \begin{bmatrix} 1 & 1 \\ 1 & 1.02 \end{bmatrix}, \qquad Y = \begin{bmatrix} 1 \\ -1 \end{bmatrix} \;\Rightarrow\; X = \begin{bmatrix} 101 \\ -100 \end{bmatrix}$$

  The responses must move in opposite directions while both drives push them together, so the drives are about 100 times the response and nearly cancel. A 0.1 % error in the estimate of $H_{11}$ changes the drive by about 5 % ($\hat X = [96.1,\ -95.2]$, against the first-order $\delta X = [-5.15,\ 5.05]$), and on the true plant response 1 comes out at 0.904 instead of 1: a 9.6 % amplitude error from a 0.1 % FRF error, a factor of about 100. A 1 % error is beyond first order and drops response 1 to 0.33. This is the mechanism behind the inverse sensitivity of Section 3, the cost of buzz rescaling at resonances in Section 6, and the nearly independent drive's sensitivity to drive-column errors in Section 7. A drive-column error enters $\delta H\,X$ directly and is amplified by $H^{-1}$, whereas a response-row phase error only rotates the phase of one response, which the diagonal does not see.
- **Cross terms as relative phases.** For a fully coherent (rank-1) drive, $Y = y\,\xi$ with $|y_i| = \sqrt{d_i}$: the diagonal fixes only the magnitudes of $y$. The phases $\varphi_i$ are free, and they are the cross terms ($\theta_{ik} = \varphi_i - \varphi_k$, coherence 1). The drive is $v = H^{-1} y$, so choosing the cross terms is choosing those phases, and a minimum-energy rule chooses the phases that minimize $\lVert H^{-1} y \rVert$. A rank-$r$ drive does the same with $r$ response patterns whose powers add.
- **More controls than drives (Section 12).** Every response realization $Y = HX$ lies in the $N$-dimensional range of $H$, so the achieved $S_{yy}$ is built from vectors in that subspace. That is why the pseudo-inverse reaches only $P S P$, where $S$ is the target and $P = H H^{+}$ is the orthogonal projector onto the range of $H$ (the pseudo-inverse drive gives $H\,(H^{+} S H^{+H})\,H^{H} = P S P$, the target with its unreachable part removed from both sides; for square invertible $H$, $P = I$). Section 12 gives a two-channel example. It is also why the diagonal problem becomes: find patterns in range($H$) whose powers per channel sum to $d_i$.
- **Positive semidefiniteness for free.** Working with the factor $L$, $S_{xx} = L L^{H}$ is always valid, which is why `achievable_response.py` and `band_average`'s `_psd_fit` optimize over $L$ rather than over $S_{xx}$.

The spectral density form remains necessary for what the amplitude form cannot express: the specification is statistical (second moments only); measurement noise and coherence below one appear as additional terms ($S_{yy} = H S_{xx} H^{H} + G_{nn}$); and FRF estimation (H1, H2, Hv) and the controller's error measures are built on spectral densities. A useful division of labour is to reason and design in amplitudes (what interferes, what cancels, what lies in the range of $H$) and to specify, measure and score in spectral densities.

## 1.2 Derivatives with respect to a complex FRF entry

The sensitivities in this report measure how a real quantity $f$ (a diagonal term, a coherence, a phase) responds to a small error in one complex FRF entry $H_{pq}$. Two devices are used.

**The log-magnitude derivative.** Write the entry in polar form, $H_{pq} = r\,e^{j\varphi}$. If its magnitude is wrong by a small fraction $\varepsilon$, so that $r \to r(1+\varepsilon)$, then

$$\Delta f \approx \varepsilon\; r\,\frac{\partial f}{\partial r} = \varepsilon\,\frac{\partial f}{\partial \ln r}$$

so $r\,\partial f/\partial r$ is the change in $f$ per unit fractional change in $|H_{pq}|$; multiply by 0.01 for a 1 % magnitude error. It is used rather than $\partial f/\partial r$ because FRF errors are naturally relative. Dividing also by $f$ gives the fully relative sensitivity of Section 4,

$$R = \frac{\partial \ln f}{\partial \ln r} = \frac{\text{per cent change in } f}{\text{per cent change in } |H_{pq}|}$$

*Example.* With independent drives $S_{yy}(i,i) = \sum_q s_q |H_{iq}|^{2}$. If one drive supplies channel $i$, then $f = s\,r^{2}$, $r\,\partial f/\partial r = 2 s r^{2} = 2f$ and $R = 2$: a 1 % FRF magnitude error gives a 2 % PSD error. In decibels, an FRF magnitude error of $x$ dB ($20\log_{10}$) gives a PSD error of $(R/2)\,x$ dB ($10\log_{10}$); since $R \le 2$ on the diagonal, the diagonal never amplifies a dB error.

**Wirtinger derivatives.** A real-valued function of a complex variable $z = a + jb$, such as $|z|^{2}$, has no ordinary complex derivative because it is not analytic. Rather than split every matrix expression into real and imaginary parts, the two real derivatives are packaged as

$$\frac{\partial}{\partial z} = \tfrac12\Bigl(\frac{\partial}{\partial a} - j\,\frac{\partial}{\partial b}\Bigr), \qquad \frac{\partial}{\partial \overline{z}} = \tfrac12\Bigl(\frac{\partial}{\partial a} + j\,\frac{\partial}{\partial b}\Bigr)$$

In practice $z$ and $\overline{z}$ are treated as independent variables and differentiated formally; for $f = |z|^{2} = z\,\overline{z}$, $\partial f/\partial z = \overline{z}$. For real $f$ this single complex derivative gives the first-order change for any complex perturbation $dz$:

$$df = 2\operatorname{Re}\!\left(\frac{\partial f}{\partial z}\,dz\right)$$

Substituting the four kinds of FRF error gives the four rows of every sensitivity table in this report:

| Error in $H_{pq}$ | $dz$ | Change in $f$ |
|---|---|---|
| Real part | $da$ | $2\operatorname{Re}(\partial f/\partial z)\,da$ |
| Imaginary part | $j\,db$ | $-2\operatorname{Im}(\partial f/\partial z)\,db$ |
| Fractional magnitude $\varepsilon$ | $z\,\varepsilon$ | $2\varepsilon\operatorname{Re}(z\,\partial f/\partial z)$ (the log-magnitude derivative) |
| Phase $d\varphi$ | $j\,z\,d\varphi$ | $-2\,d\varphi\operatorname{Im}(z\,\partial f/\partial z)$ |

*Check with $f = |z|^{2}$:* $\partial f/\partial z = \overline{z}$; the real-part row gives $2\operatorname{Re}\overline{z} = 2a$, matching $\partial(a^{2}+b^{2})/\partial a$, and the phase row gives $-2\operatorname{Im}(z\overline{z}) = 0$, as it must, since a phase change leaves $|z|$ unchanged.

*In the report.* Section 2 computes one Wirtinger derivative, $\partial S_{yy}(i,i)/\partial H_{iq} = \overline{g_{iq}}$, and every row of its table follows from these substitutions. The phase result of Section 4 follows the same way: with independent drives $H_{iq}\,\overline{g_{iq}} = s_q |H_{iq}|^{2}$ is real, so the phase row is zero.

# 2. Forward problem: sensitivity of $S_{yy}(i,i)$

Writing out the diagonal term,

$$S_{yy}(i,i) = \sum_{k=1}^{N}\sum_{l=1}^{N} H_{ik}\,S_{xx}(k,l)\,\overline{H_{il}}$$

Only row $i$ of $H$ enters $S_{yy}(i,i)$. Define

$$g = H\,S_{xx}, \qquad g_{iq} = \sum_{l} H_{il}\,S_{xx}(l,q)$$

Then, for a perturbation of element $H_{pq}$:

| Derivative of $S_{yy}(i,i)$ with respect to | Result |
|---|---|
| $H_{pq}$ (Wirtinger) | $\delta_{ip}\,\overline{g_{iq}}$ |
| $\operatorname{Re} H_{pq}$ | $2\,\delta_{ip}\operatorname{Re}\,g_{iq}$ |
| $\operatorname{Im} H_{pq}$ | $2\,\delta_{ip}\operatorname{Im}\,g_{iq}$ |
| $\ln\lvert H_{pq}\rvert$ (log-magnitude) | $2\,\delta_{ip}\operatorname{Re}\!\left[H_{iq}\,\overline{g_{iq}}\right]$ |
| phase $\varphi_{pq}$ | $-2\,\delta_{ip}\operatorname{Im}\!\left[H_{iq}\,\overline{g_{iq}}\right]$ |

**Sum rules (useful checks).** Because $\sum_q H_{iq}\overline{g_{iq}} = S_{yy}(i,i)$:

$$\sum_{q}\frac{\partial S_{yy}(i,i)}{\partial \ln|H_{iq}|} = 2\,S_{yy}(i,i), \qquad \sum_{q}\frac{\partial S_{yy}(i,i)}{\partial \varphi_{iq}} = 0$$

Scaling row $i$ of $H$ by $(1+\varepsilon)$ scales $S_{yy}(i,i)$ by $(1+\varepsilon)^2$, and a phase common to the whole row has no effect.

# 3. Inverse problem: sensitivity of $S_{xx}(j,j)$

For square, invertible $H$, $G = H^{-1}$ and $dG = -G\,dH\,G$. Substituting into $S_{xx} = G S_{yy} G^{H}$:

$$dS_{xx} = -\,G\,dH\,S_{xx} \;-\; S_{xx}\,dH^{H}\,G^{H}$$

Define, for each output drive $j$ and FRF element $(p,q)$,

$$c_{jpq} = G_{jp}\,S_{xx}(q,j)$$

| Derivative of $S_{xx}(j,j)$ with respect to | Result |
|---|---|
| $H_{pq}$ (Wirtinger) | $-\,c_{jpq}$ |
| $\operatorname{Re} H_{pq}$ | $-2\operatorname{Re}\,c_{jpq}$ |
| $\operatorname{Im} H_{pq}$ | $+2\operatorname{Im}\,c_{jpq}$ |
| $\ln\lvert H_{pq}\rvert$ (log-magnitude) | $-2\operatorname{Re}\!\left[c_{jpq}\,H_{pq}\right]$ |
| phase $\varphi_{pq}$ | $+2\operatorname{Im}\!\left[c_{jpq}\,H_{pq}\right]$ |

**Sum rule.** Summing the log-magnitude sensitivities over all $(p,q)$ gives

$$\sum_{p,q}\frac{\partial S_{xx}(j,j)}{\partial \ln|H_{pq}|} = -2\,S_{xx}(j,j)$$

consistent with $S_{xx} \propto |H|^{-2}$ under a uniform scaling of $H$. The phase sensitivities obey a companion rule,

$$\sum_{p,q}\frac{\partial S_{xx}(j,j)}{\partial \varphi_{pq}} = 0$$

because rotating every entry of $H$ by the same phase multiplies $G$ by $e^{-j\varphi}$ and $G^{H}$ by $e^{+j\varphi}$, leaving $S_{xx}$ unchanged. (Both follow from $\sum_p G_{jp} H_{pq} = \delta_{jq}$, which collapses $\sum_{p,q} c_{jpq} H_{pq}$ to $S_{xx}(j,j)$.)

Unlike the forward case, every element of $H$ can affect every drive. The size of the sensitivity is set by $G_{jp}$, so it grows with the conditioning of $H$: lines where $H$ is nearly singular are where FRF errors are amplified most.

**What the sum rules mean.** A uniform 1 % error on every FRF entry changes every drive power by $-2$ %, and a common phase error changes nothing, however badly conditioned $H$ is. The individual sensitivities, by contrast, grow with the conditioning. When they are large, the sum rules force them to be of opposite sign and nearly cancel: common-mode errors (the same gain or phase error on every channel, such as a reference calibration error or a common group delay) are benign, while differential errors between entries (noise, leakage, one channel's calibration, a phase error in one drive path) are amplified.

*Example.* Two drives that both excite one dominant mode, with a slight difference in magnitude and phase:

$$H = \begin{bmatrix} 1 & 0.98\,e^{j2^\circ} \\ 1 & 1 \end{bmatrix}, \qquad \sigma = 1.99,\ 0.0201, \qquad \operatorname{cond}(H) = 99$$

The target $S_{yy} = I$ (equal, uncorrelated responses) requires $S_{xx}(1,1) = 1230$ and $S_{xx}(2,2) = 1255$, about 31 dB of drive above the response, because the drives cancel along the dominant mode. The relative log-magnitude sensitivities of $S_{xx}(1,1)$ (per cent change per 1 % change in $|H_{pq}|$) are

| | column 1 | column 2 |
|---|---|---|
| row 1 | −25.8 | +24.8 |
| row 2 | +23.8 | −24.8 |

They sum to $-2.0$, yet each is about 13 times the sum. A 1 % error in $H_{11}$ alone changes $S_{xx}(1,1)$ by −24 % (−1.2 dB) and one in $H_{12}$ alone by +23 % (+0.9 dB), while the same 1 % on all four entries gives −2 %. The phase sensitivities are ±43 per radian (about ±0.75 per degree) and sum to zero:

| Phase error in | 0.1° (exact) | 1° (exact) | 1° (first-order) |
|---|---|---|---|
| $H_{11}$ | +0.33 dB | +3.6 dB | +2.4 dB |
| $H_{12}$ | −0.32 dB | −2.9 dB | −6.0 dB |
| all four entries | 0 | 0 | 0 |

A 1° phase error in a single FRF therefore moves the drive by about 3 dB. At 0.1° the first-order prediction is accurate (+0.31 dB against +0.33 dB exact); at 1° the change is already beyond first order (the linear range ends near $1/43$ rad ≈ 1.3°) and asymmetric. For contrast, the well-conditioned

$$H = \begin{bmatrix} 1 & 0.3\,e^{j2^\circ} \\ 0.3 & 1 \end{bmatrix}, \qquad \operatorname{cond}(H) = 1.9$$

with the same target gives log-magnitude sensitivities of −2.20, +0.36, +0.20 and −0.36 (still summing to −2), and phase sensitivities of 0.008 per radian: a 1° error changes the drive by less than 0.01 dB.

**Limitations.**

- *Tall $H$ ($M > N$, full column rank).* The pseudo-inverse derivative has an additional term,
  $dG = -G\,dH\,G + G\,G^{H}\,dH^{H}\,(I - H G)$, which must be added to the result above.
- *Truncated pseudo-inverse.* With the singular-value cutoff (typically $10^{-3}\,\sigma_{\max}$), the formulas hold on the retained subspace and are valid only away from frequency lines where a singular value crosses the cutoff; at such a crossing $S_{xx}$ is discontinuous in $H$.

# 4. Independent drives: $S_{xx}$ diagonal

With $S_{xx} = \operatorname{diag}(s_1,\dots,s_N)$, $g_{iq} = H_{iq}\,s_q$ and the forward result reduces to

$$S_{yy}(i,i) = \sum_{q=1}^{N} s_q\,|H_{iq}|^{2}$$

| Derivative of $S_{yy}(i,i)$ with respect to | Result |
|---|---|
| $\operatorname{Re} H_{iq}$ | $2\,s_q\operatorname{Re} H_{iq}$ |
| $\operatorname{Im} H_{iq}$ | $2\,s_q\operatorname{Im} H_{iq}$ |
| $\ln\lvert H_{iq}\rvert$ (log-magnitude) | $2\,s_q\,\lvert H_{iq}\rvert^{2}$ |
| phase $\varphi_{iq}$ | $0$ (exactly, not only to first order) |

Rows other than $i$ do not affect $S_{yy}(i,i)$.

The most useful form is the **relative sensitivity**

$$R_{iq} = \frac{\partial \ln S_{yy}(i,i)}{\partial \ln |H_{iq}|} = \frac{2\,s_q\,|H_{iq}|^{2}}{S_{yy}(i,i)} = 2 \times \bigl(\text{fraction of response } i \text{ supplied by drive } q\bigr)$$

Properties:

- $0 \le R_{iq} \le 2$, and each row sums to exactly 2.
- A 1 % error in $|H_{iq}|$ produces an $R_{iq}$ % error in $S_{yy}(i,i)$.
- The worst case is $R_{iq} = 2$, where a single drive supplies all of response $i$: a 1 % FRF magnitude error becomes a 2 % PSD error (0.086 dB).
- The result is exact rather than linearized. A fractional magnitude error $\delta$ in $H_{iq}$ changes $S_{yy}(i,i)$ by exactly $s_q\,|H_{iq}|^{2}\,\bigl[(1+\delta)^{2}-1\bigr]$.

**FRF phase errors have no effect on the diagonal of $S_{yy}$ when the drives are independent.** They do affect the off-diagonal terms (cross-spectra, coherence and relative phase between control channels), treated next.

# 5. Independent drives: coherence and phase of the cross terms

For a pair of controls $(i,k)$ with $S_{xx} = \operatorname{diag}(s_q)$:

$$S_{yy}(i,k) = \sum_{q=1}^{N} a_q, \qquad a_q = s_q\,H_{iq}\,\overline{H_{kq}}$$

$$\gamma^{2}_{ik} = \frac{|S_{yy}(i,k)|^{2}}{S_{yy}(i,i)\,S_{yy}(k,k)}, \qquad \theta_{ik} = \arg S_{yy}(i,k)$$

Each drive $q$ contributes a phasor $a_q$ to the cross-spectrum. Define its **complex share**

$$\rho_q = \frac{a_q}{S_{yy}(i,k)}, \qquad \sum_q \rho_q = 1, \qquad |\rho_q| = \frac{\sqrt{R_{iq}\,R_{kq}}}{2\,\gamma_{ik}}$$

where $R_{iq}$, $R_{kq}$ are the diagonal relative sensitivities of Section 4. Only rows $i$ and $k$ of $H$ affect the pair.

| Perturbation | $\partial \gamma^{2}_{ik}$ | $\partial \theta_{ik}$ |
|---|---|---|
| $\ln\lvert H_{iq}\rvert$ (row $i$ magnitude) | $\gamma^{2}_{ik}\,\bigl(2\operatorname{Re}\rho_q - R_{iq}\bigr)$ | $\operatorname{Im}\rho_q$ |
| $\varphi_{iq}$ (row $i$ phase) | $-2\,\gamma^{2}_{ik}\operatorname{Im}\rho_q$ | $\operatorname{Re}\rho_q$ |
| $\ln\lvert H_{kq}\rvert$ (row $k$ magnitude) | $\gamma^{2}_{ik}\,\bigl(2\operatorname{Re}\rho_q - R_{kq}\bigr)$ | $\operatorname{Im}\rho_q$ |
| $\varphi_{kq}$ (row $k$ phase) | $+2\,\gamma^{2}_{ik}\operatorname{Im}\rho_q$ | $-\operatorname{Re}\rho_q$ |

Phase derivatives are in radians per radian (equivalently degrees per degree). Magnitude derivatives are per unit fractional change in $|H|$: multiply by 0.1 for a 10 % error.

**Structural properties.**

- *Common error on a response row* (for example a sensor gain or delay error on control $i$): coherence is unchanged, and $\theta_{ik}$ shifts by exactly the row phase error. The magnitude derivatives sum to $\gamma^2(2-2)=0$ along a row.
- *Common error on a drive column* (for example a phase or delay error in drive $q$'s amplifier or shaker): $a_q$ is unchanged, so **coherence and phase of every cross term are unaffected** by column phase. Column magnitude error is equivalent to a change in $s_q$.
- *A single dominant drive* ($\gamma^{2}_{ik} \to 1$, all $\rho_q$ real and in phase): the coherence derivatives vanish to first order. Coherence is insensitive at isolated, lightly damped modes.
- *Low coherence*: the phase sensitivity is bounded by $|\rho_q| \le 1/\gamma_{ik}$ and grows as coherence falls. The phase of a weak cross-spectrum is the sum of nearly cancelling phasors and is ill-conditioned.
- Unlike the diagonal case, these results are first-order (linearized), not exact.

**Example: the 3 × 3 system of Section 10 with equal independent drives.** For each control pair, the coherence and the largest sensitivity over the six FRF entries in rows $i$ and $k$:

*Cross-spectrum phase sensitivity, max $|\partial\theta_{ik}/\partial\varphi|$ (degrees per degree of FRF phase error)*

| Line (Hz) | $\gamma^2_{12}$ | $\partial\theta_{12}$ | $\gamma^2_{13}$ | $\partial\theta_{13}$ | $\gamma^2_{23}$ | $\partial\theta_{23}$ |
|---|---|---|---|---|---|---|
| 34 | 0.88 | 0.83 | 0.88 | 0.84 | 1.00 | 0.78 |
| 80 | 0.01 | 2.14 | 0.64 | 0.91 | 0.27 | 0.65 |
| 120 | 0.96 | 0.69 | 1.00 | 0.69 | 0.98 | 0.68 |
| 310 | 0.57 | 0.65 | 0.96 | 0.74 | 0.65 | 0.60 |
| 640 | 1.00 | 0.52 | 0.98 | 0.52 | 0.99 | 0.52 |
| 900 | 0.86 | 0.60 | 0.08 | 0.55 | 0.08 | 1.54 |
| 1150 | 0.96 | 0.47 | 0.89 | 0.50 | 0.94 | 0.54 |
| 1800 | 0.89 | 0.49 | 0.83 | 0.48 | 0.77 | 0.37 |

*Coherence and phase sensitivity to FRF magnitude, and coherence sensitivity to FRF phase*

| Line (Hz) | Pair | max $\lvert\partial\gamma^2/\partial\ln\lvert H\rvert\rvert$ | max $\lvert\partial\gamma^2/\partial\varphi\rvert$ (per rad) | max $\lvert\partial\theta/\partial\ln\lvert H\rvert\rvert$ (rad) |
|---|---|---|---|---|
| 80 | (1,2) | 0.07 | 0.02 | 0.76 |
| 310 | (1,2) | 0.26 | 0.39 | 0.34 |
| 310 | (2,3) | 0.23 | 0.41 | 0.31 |
| 640 | (1,2) | 0.00 | 0.02 | 0.01 |
| 900 | (1,3) | 0.05 | 0.22 | 1.36 |
| 900 | (2,3) | 0.16 | 0.19 | 1.17 |
| 1800 | (1,3) | 0.37 | 0.03 | 0.02 |

*Phase amplification against coherence, all lines 4 to 4096 Hz, all three pairs*

| Coherence $\gamma^2$ | Lines × pairs | Median max $\lvert\partial\theta/\partial\varphi\rvert$ | 95th percentile |
|---|---|---|---|
| 0.90 – 1.00 | 624 | 0.51 | 0.75 |
| 0.50 – 0.90 | 4690 | 0.50 | 0.62 |
| 0.20 – 0.50 | 251 | 0.77 | 1.10 |
| 0.05 – 0.20 | 392 | 1.12 | 1.66 |
| below 0.05 | 184 | 2.09 | 6.62 |

**Observations.**

- *Phase of the cross terms.* Where coherence is above about 0.5, a phase error in one FRF entry passes into the cross-spectrum phase at about half strength (0.5 to 0.8 deg/deg). Below $\gamma^2 \approx 0.2$ it is amplified, by a median of 2 and up to 6.6 at the lowest coherences.
- *Magnitude errors move cross-spectrum phase only when coherence is low.* At 900 Hz, pair (1,3) with $\gamma^2 = 0.08$, a 10 % magnitude error in one FRF entry rotates $\theta_{13}$ by about $0.1 \times 1.36$ rad $\approx 8°$. At 640 Hz ($\gamma^2 \approx 1$) the same error moves it by less than 0.1°.
- *Coherence* is most sensitive at intermediate coherence (0.3 to 0.9) where two or more drives contribute comparably: about 0.2 to 0.4 per unit log-magnitude, so a 10 % FRF magnitude error changes $\gamma^2$ by 0.02 to 0.04. A 5° phase error (0.087 rad) at 310 Hz changes $\gamma^2$ by about 0.035. Near $\gamma^2 = 1$ coherence is essentially insensitive.
- *Practical consequence for filling Syy cross terms from an independent-drive (buzz) test:* coherence values are robust, and phase values are robust where coherence is moderate to high. Phase at low-coherence lines is unreliable and is also the least important, because a low-coherence cross term carries little energy; a coherence threshold below which phase is not trusted is justified.

# 6. Rescaling the buzz diagonals: what it requires of $S_{xx}$

**Question.** A buzz test (independent drives, $S^{b}_{xx}$ diagonal) achieves response diagonals $d^{b}$, for example $(0.1,\ 1,\ 0.3)$ on a 3 × 3 system. We want different diagonals $d^{t}$, for example $(0.5,\ 0.5,\ 0.5)$. Coupled (non-independent) drives are allowed. What drive is required?

**Keeping the buzz coherence and phase.** Building the target cross terms from the buzz coherence and phase is the same as rescaling the buzz matrix by a real diagonal matrix:

$$S^{t}_{yy} = T\,S^{b}_{yy}\,T, \qquad T = \operatorname{diag}(t_i), \quad t_i = \sqrt{d^{t}_i / d^{b}_i}$$

For the example the PSD factors are $(5,\ 0.5,\ 1.67)$ and the amplitude factors are $t = (2.24,\ 0.71,\ 1.29)$. Since $S^{b}_{yy} = H S^{b}_{xx} H^{H}$, for square invertible $H$ the required drive is exactly

$$S_{xx} = K\,S^{b}_{xx}\,K^{H}, \qquad K = H^{-1}\,T\,H$$

The new drive is the buzz drive passed through $K$, the response-side diagonal scaling carried back to the drive side by a similarity transform.

**Properties.**

- *The drives must be coupled.* With $S^{b}_{xx} = I$, $S_{xx} = K K^{H}$, which is diagonal only if the scaling is uniform ($T = c\,I$, simply raise every drive by $c$) or $H$ is itself nearly diagonal. Any change of the *ratios* between control channels requires correlated drives.
- *Drive power has a floor, and conditioning adds to it.* The floor is the drive power needed if every control had its own private drive; coupling only adds to it. With a unit buzz drive ($S^{b}_{xx} = I$) the total drive power is
  $$\operatorname{tr}\,S_{xx} = \operatorname{tr}\,K K^{H} = \sum_k \sigma_k(K)^{2}$$
  $K = H^{-1} T H$ is similar to $T$, so its eigenvalues are the scale factors $t_i$ whatever $H$ is. Schur's inequality states that the squared singular values of a matrix sum to at least the squared magnitudes of its eigenvalues, so
  $$\operatorname{tr}\,S_{xx} \;\ge\; \sum_i t_i^{2}$$
  the sum of the requested PSD scale factors. For an uncoupled plant ($H$ diagonal, drive $i$ feeding only control $i$), scaling response $i$ by $t_i^{2}$ means scaling drive $i$ by $t_i^{2}$, so $K = T$ and the floor is met exactly; it is also met whenever $K$ is normal, for example for unitary $H$. For the example the factors 5, 0.5 and 1.67 sum to 7.17, or 2.39 times the buzz power per drive. The target total response (1.5) is about the same as the buzz total (1.4), yet the drive must rise by at least 2.4 times: the floor adds the factors rather than balancing them, so the channel raised 5 times costs more than the one lowered 2 times saves.

  When $H$ couples the channels, $K$ keeps the same eigenvalues but becomes non-normal, and the off-diagonal shear raises its singular values. The same scale factors applied to 3 × 3 plants of increasing condition number (random unitary singular vectors) give:

  | Plant | cond($H$) | Drive power per drive (× buzz) | Singular values of $K$ |
  |---|---|---|---|
  | diagonal (uncoupled) | 3.2 | **2.39 (floor)** | 2.24, 1.29, 0.71 (equal to $t$) |
  | unitary (coupled, energy preserving) | 1 | 2.39 (floor) | 2.24, 1.29, 0.71 |
  | random | 3 | 2.95 | 2.63, 1.24, 0.63 |
  | random | 10 | 4.5 | 2.98, 2.12, 0.32 |
  | random | 30 | 96 | 16.9, 1.30, 0.093 |
  | random | 100 | 1,320 | 62.9, 1.35, 0.024 |

  Every plant pays at least the floor, and above it the cost is set by conditioning, growing roughly as $\operatorname{cond}(H)^{2}$ beyond a condition number of about 10; the largest singular value of $K$ can reach $\operatorname{cond}(H)\cdot\max_i t_i$. The floor is the unavoidable price of the scale factors themselves; everything above it is the price of the plant's coupling, and at a resonance that part dominates by orders of magnitude (see the example below).
- *The target is reached exactly, including the buzz coherence and phase*, for square invertible $H$. For tall $H$ ($M > N$) the rescaled matrix generally lies outside what $H$ can produce, and only a least-squares fit is possible.

**Can independent drives do it?** With $S_{xx} = \operatorname{diag}(s)$ the diagonals are $A\,s$ with $A_{iq} = |H_{iq}|^{2}$, so independent drives work only if $A\,s = d^{t}$ has a solution with every $s_q \ge 0$. The resulting cross terms are then whatever $H$ produces, not the buzz cross terms.

**Diagonals only, minimum drive.** If only the diagonals are fixed and the cross terms are free, the drive of least total power solves
$\min\;\operatorname{tr}\,S_{xx}$ subject to $\operatorname{diag}(H S_{xx} H^{H}) = d^{t}$, $S_{xx} \succeq 0$.

**Example: the 3 × 3 system of Section 10** (buzz with $S^{b}_{xx} = I$), scaling by the example factors at every line:

| Line (Hz) | cond($H$) | Drive power, buzz coherence kept (× buzz) | Minimum drive power, diagonals only (× buzz) | Drive coherence (buzz coherence kept) |
|---|---|---|---|---|
| 34 (mode 1) | 4100 | 307,800 | 185,000 | ≈ 1 |
| 80 | 79 | 318 | 18 | ≈ 1 |
| 120 (mode 2) | 530 | 7,350 | 2,850 | ≈ 1 |
| 310 (mode 3) | 15 | 9.6 | 8.3 | 0.67 – 0.85 |
| 640 (mode 4) | 470 | 16,100 | 8,100 | ≈ 1 |
| 900 | 10 | 8.8 | 6.2 | 0.35 – 0.83 |
| 1150 (mode 5) | 16 | 24 | 21 | 0.44 – 0.94 |
| 1800 (mode 6) | 7 | 9.4 | 8.1 | 0.06 – 0.94 |

**How to read the table.** At every line the buzz is unit independent drives ($S^{b}_{xx} = I$), and the request is to scale the response diagonals by the example factors $(5,\ 0.5,\ 1.67)$. Drive power is the average drive PSD, $\operatorname{tr}\,S_{xx}/3$, relative to the buzz drive: 1 means the same drive as the buzz, and 307,800 means 55 dB more.

- *Drive power, buzz coherence kept*: the drive $K K^{H}$ that meets the new diagonals and also reproduces the buzz coherence and phase between controls exactly (target $T S^{b}_{yy} T$).
- *Minimum drive power, diagonals only*: the least drive power that meets the new diagonals with the cross terms left free. It is always at or below the first column and is the cheapest possible rescale.
- *Drive coherence*: the coherence between the drive signals of the first-column drive, as a range over the pairs (1,2), (1,3) and (2,3). The buzz drives have coherence 0; values near 1 mean the three drives have become one correlated signal.

At 310 Hz (mode 3, cond 15), keeping the buzz cross terms costs 9.6 times the buzz drive (+9.8 dB), about 4 times the floor of 2.39 from the scale factors alone; freeing the cross terms saves little (8.3 times, +9.2 dB), and the drives are partly correlated (0.67 to 0.85). At 34 Hz (mode 1, cond 4100), keeping the buzz cross terms costs 307,800 times (+55 dB) and even the cheapest drive costs 185,000 times (+53 dB). There the drives must nearly cancel each other's excitation of the dominant mode: $K$ is dominated by one very large singular value (up to $\operatorname{cond}(H)\cdot\max_i t_i$), so $S_{xx} = K K^{H}$ is essentially a single drive pattern and the drive coherence approaches 1. Freeing the cross terms helps only about 2 times because the cost is set by the mode shape, not by the cross-term choice (see the observations below). Away from the resonances, several modes contribute comparably, the response ratios are not locked, and except at 80 Hz the rescale costs 6 to 24 times the buzz drive with only partly coherent drives. At 80 Hz (cond 79) keeping the buzz cross terms costs 318 times, but freeing them brings this down to 18 times.

Over the full band, keeping the buzz coherence costs a median of 9 and a 95th percentile of 708 times the buzz drive power, and the logarithm of that cost correlates with $\log\,\operatorname{cond}(H)$ at 0.98.

**Observations.**

- *Independent drives are infeasible at every line* of this example: the nonnegative solve of $A\,s = d^{t}$ always required at least one negative drive PSD.
- *Freeing the cross terms helps less than expected.* The minimum-power drive is **fully coherent (rank 1)** at every line, so the achieved $S_{yy}$ has coherence 1 between all controls and the buzz cross terms are lost, yet it still needs about half the power of the buzz-coherence solution at resonances.
- *The cost is physical, not a property of the cross-term choice.* At a lightly damped resonance one mode dominates and $H$ is nearly rank 1: every drive produces the same response pattern, the mode shape $\varphi$, so the diagonal ratios are fixed at $\varphi_i^{2}$ (this is what fixes buzz ratios such as $0.1 : 1 : 0.3$). Changing those ratios by 10 : 1 means forcing the response away from the mode shape, and the only way to do that is to drive the other modes, which are far off resonance there, very hard.
- *Interaction with the pseudo-inverse cutoff.* At 34 Hz, $\operatorname{cond}(H) = 4100$ exceeds the $10^{-3}$ cutoff. The truncated pseudo-inverse discards the expensive direction, so the target is simply missed there rather than driven at 185,000 times buzz power.
- *Between modes* ($\operatorname{cond}(H)$ about 10 to 20) the rescale costs a reasonable 6 to 10 times the buzz drive with moderate drive coherence.

**Practical consequence.** Near resonances a realistic target should stay close to the buzz diagonal ratios, or the control should accept diagonal error under a drive limit (for example a weighted least-squares fit with a cap on drive trace). Large changes of the ratios between control channels are achievable at reasonable cost only at well-conditioned lines.

# 7. Relation to Smallwood's nearly independent drive algorithm

The nearly independent drive (NID) law, `control_laws/independent_drive_control.py` in the Rattlesnake repository, is the Section 6 rescale applied to a *modelled* buzz rather than a measured one.

**The steps side by side.**

| NID step (as implemented) | Meaning | Report section |
|---|---|---|
| 3.1: solve $\lvert H\rvert^{2} s = d^{\text{spec}}$ by non-negative least squares | Can independent drives meet the diagonals? | Section 6 feasibility test; the $\lvert H\rvert^{2}$ map of Section 4 |
| 3.2: $S^{0}_{yy} = H\,\operatorname{diag}(s)\,H^{H}$ | A buzz computed from the model at the solved levels $s$, instead of measured with unit drives | Section 6 with $S^{b}_{xx} = \operatorname{diag}(s)$ |
| 3.3–3.4: $\hat S_{yy} = S_c\,S^{0}_{yy}\,S_c$, $\;S_c = \operatorname{diag}\sqrt{d^{\text{spec}}_i / S^{0}_{yy}(i,i)}$ | Real diagonal rescale; preserves coherence and phase | Section 6, $T = S_c$ |
| 3.5: $X = H^{+}\,\hat S_{yy}\,H^{+H}$ | The drive | Section 6: $X = K\,\operatorname{diag}(s)\,K^{H}$, $\;K = H^{+} S_c H$ |

NID therefore is the Section 6 formula with one refinement: it **chooses the buzz levels $s$ so that the rescale it then needs, $S_c$, is as close to the identity as the $\lvert H\rvert^{2}$ map allows.** When the non-negative solve is exact, $S_c = I$, $K = I$ and the drive is independent (the law's exact branch). Otherwise the cost and coupling of the remaining rescale are as described in Section 6.

**The law run on the 3 × 3 system.** `independent_drive_solve` was loaded the way Rattlesnake loads a law and run with the Section 6 target (diagonal-only specification), with pseudo-inverse truncation and level caps disabled for a like-for-like comparison:

| Line (Hz) | cond($H$) | Unit-buzz rescale: power (× buzz), mean drive coherence | NID: power, mean drive coherence | NID $S_{yy}$ coherence 12 / 13 / 23 |
|---|---|---|---|---|
| 34 | 4100 | 307,800, 1.00 | 271,200, 1.00 | 0.20 / 0.14 / 0.99 |
| 80 | 79 | 318, 0.99 | 180, 1.00 | 0.00 / 0.91 / 0.09 |
| 120 | 530 | 7,350, 1.00 | 7,380, 1.00 | 1.00 / 1.00 / 1.00 |
| 310 | 15 | 9.6, 0.79 | 8.4, 1.00 | 1.00 / 1.00 / 1.00 |
| 640 | 470 | 16,080, 1.00 | 14,470, 1.00 | 1.00 / 1.00 / 1.00 |
| 900 | 10 | 8.8, 0.62 | 10.5, 0.79 | 0.57 / 0.16 / 0.55 |
| 1150 | 16 | 24.4, 0.68 | 22.4, 1.00 | 1.00 / 1.00 / 1.00 |
| 1800 | 7 | 9.4, 0.39 | 9.1, 0.44 | 0.99 / 0.80 / 0.88 |

**Observations.**

- *The target is met exactly* at every line (diagonal error $10^{-10}$ dB or less). Only 1 of 2047 lines took the independent (exact) branch.
- *NID does not escape the physical cost of Section 6.* Over the band its drive power is a median 0.97 times the unit-buzz rescale (5th to 95th percentile 0.43 to 1.03). It remains very large at resonances and stays above the diagonals-only minimum of Section 6 (271,000 against 185,000 at 34 Hz), which bounds every method.
- *"Nearly independent" frequently comes out fully coherent.* Non-negative least squares zeroed a median of 1 of the 3 drives, so the modelled buzz $S^{0}_{yy}$ is rank-deficient; the rescale preserves that, and at many lines (120, 310, 640, 1150 Hz) both the drive and the response have coherence 1. The law's own documentation reports the same on real rigs (median drive coherence 0.564 on the RC plate, with 12 drives and 48 controls, and 0.835 on the rig with 6 drives and 8 controls). Section 6 gives the reason: at resonance-dominated lines $H$ is nearly rank 1, and changing the diagonal ratios forces correlated drives whatever the algorithm.
- *The truncation cutoff behaves as Section 6 predicts.* With the law's default `rcond = -0.05` the median line is unaffected (0.00 dB), but ill-conditioned lines miss the target by up to 26 dB because the truncated pseudo-inverse drops the expensive direction. The law then sets the overall level explicitly (`_set_predicted_response_trace`), which restores the trace but not the individual diagonals.

**How the sensitivity results apply to NID.**

- *Step 3.1 depends only on $\lvert H\rvert$.* FRF phase errors do not affect the independent-drive levels at all (Section 4); magnitude errors enter weighted by $R_{iq}$. The $\lvert H\rvert^{2}$ solve has its own conditioning, distinct from that of $H$.
- *Step 3.5 is the inverse problem of Section 3*, so FRF errors, including phase, re-enter there, scaled by $H^{+}$.
- *Response-channel phase errors cancel exactly.* Because the target's cross terms are built from the same $H$ that is inverted, a phase error common to a response row ($H \to \Phi H$, $\Phi$ diagonal with unit-magnitude entries) gives $S^{0}_{yy} \to \Phi S^{0}_{yy}\Phi^{H}$, leaves $S_c$ unchanged, and the diagonal matrices commute through $K$, so the drive is unchanged:
  $$X' = (\Phi H)^{-1}\,\Phi\,\hat S_{yy}\,\Phi^{H}\,(\Phi H)^{-H} = X$$
  Numerically (random phase of any size per channel and line) the drive changed by $8\times10^{-11}$ relative and the true response by $2\times10^{-10}$ dB.
- *Drive-side (column) errors are not compensated.* A drive solved from an estimate $H\Psi$ ($\Psi$ diagonal) and applied to the true plant gives $H X' H^{H} \ne$ target whenever $X'$ is coupled. On the 3 × 3 system, worst control channel per line:

| FRF error on each drive column (random sign) | Median | 95th percentile | Worst line |
|---|---|---|---|
| ±1° phase | 0.04 dB | 0.81 dB | 23 dB |
| ±5° phase | 0.46 dB | 5.3 dB | 38 dB |
| ±5 % gain | 0.74 dB | 5.3 dB | 23 dB |

  The large errors are at the ill-conditioned (resonance) lines, where the drive is strongly coupled and relies on near-cancellation between drives.

**Summary.** NID is the buzz rescale with model-chosen buzz levels. It selects the starting point that minimizes the rescale, but the cost of the rescale, and the coupling it forces, are set by cond($H$) and the mode shapes, which is what Section 6 quantifies. Its target cross terms make it immune to response-channel phase errors, but not to drive-side FRF errors, to which it is most sensitive exactly where it issues heavily coupled drives.

# 8. Drive-limited weighted least-squares rescale

Sections 6 and 7 show that meeting rescaled diagonals exactly can require enormous drive at ill-conditioned lines. The practical alternative is to accept diagonal error under a drive limit. At each line:

$$\min_{X \succeq 0}\ \sum_i w_i\left(\frac{a_i(X) - d_i}{d_i}\right)^{2} \quad \text{subject to} \quad \operatorname{tr} X \le P_{\max}, \qquad a_i(X) = \bigl(H X H^{H}\bigr)_{ii}$$

with the drive limit $P_{\max}$ expressed as a multiple of the unit-buzz drive power. The target is that of Section 6 (buzz diagonals $0.1, 1, 0.3$ rescaled to $0.5, 0.5, 0.5$), with equal relative weights. Three forms were compared:

- **A, buzz coherence kept:** move part of the way from the buzz diagonals to the target, $d_b^{1-\beta} d_t^{\beta}$, by the Section 6 rescale $K_\beta = H^{-1} T^{\beta} H$, plus one overall gain; $\beta$ and the gain are chosen under the limit. The cross terms keep the buzz coherence and phase exactly.
- **B, free cross terms, linear relative least squares:** the problem above. It is convex, solved by accelerated projected gradient (projection onto $X \succeq 0$, $\operatorname{tr} X \le P_{\max}$) warm-started from A. Convergence was confirmed: five times more iterations left the objective unchanged, and it is below A's at every line.
- **C, dB-balanced:** the same solver, iteratively reweighted ($w_i d_i^2 / a_i^2$) so that the objective approximates $\sum_i w_i (\ln a_i - \ln d_i)^2$. This is a heuristic, not a guaranteed optimum of the dB problem.

For reference, scaling the buzz uniformly (no change of drive shape) leaves a worst-channel error of 5.0 dB at every line, for 1.6 times the buzz drive power.

**Worst-channel error per line, over the band (4 to 4096 Hz):**

| Drive limit (× buzz) | A: median / 95th / worst (dB) | B: median / 95th / worst (dB) | C: median / 95th / worst (dB) | Lines met exactly |
|---|---|---|---|---|
| 1 | 6.8 / 8.7 / 9.1 | 5.2 / 7.6 / 11.1 | 3.6 / 5.3 / 7.2 | 0 % |
| 3 | 3.3 / 8.1 / 9.2 | 2.3 / 5.8 / 10.6 | 2.1 / 3.8 / 7.1 | 8 % |
| 10 | 0 / 7.2 / 9.0 | 0 / 3.9 / 10.4 | 0 / 2.7 / 7.0 | 83 % |
| 30 | 0 / 6.0 / 8.8 | 0 / 2.5 / 9.1 | 0 / 1.9 / 6.6 | 92 % |
| 100 | 0 / 4.3 / 8.7 | 0 / 1.5 / 7.9 | 0 / 1.1 / 5.3 | 93 % |
| 1000 | 0 / 0 / 8.4 | 0 / 0 / 5.7 | 0 / 0 / 3.6 | 98 % |

**The same errors split into overshoot and undershoot (worst channel per line):**

| Limit | Method | Overshoot 95th / worst (dB) | Undershoot 95th / worst (dB) | Lines over +3 dB |
|---|---|---|---|---|
| 3 | A | 1.1 / 1.2 | 8.1 / 9.2 | 0 % |
| 3 | B | 0.6 / 1.1 | 5.8 / 10.6 | 0 % |
| 3 | C | 3.8 / 7.1 | 3.0 / 5.6 | 8.2 % |
| 10 | A | 1.1 / 1.2 | 7.2 / 9.0 | 0 % |
| 10 | B | 0.5 / 0.8 | 3.9 / 10.4 | 0 % |
| 10 | C | 2.5 / 7.0 | 2.5 / 5.5 | 4.5 % |
| 100 | A | 0.9 / 1.2 | 4.3 / 8.7 | 0 % |
| 100 | B | 0.4 / 0.7 | 1.5 / 7.9 | 0 % |
| 100 | C | 1.0 / 5.3 | 1.1 / 3.0 | 0.5 % |

**Per-channel error at selected lines, limit 10 × buzz (form C shown per channel):**

| Line (Hz) | Worst-channel error A / B / C (dB) | C channels 1 / 2 / 3 (dB) | C drive power (× buzz) |
|---|---|---|---|
| 34 | 8.95 / 4.55 / 3.34 | −0.21 / +3.34 / −1.91 | 10.0 |
| 80 | 6.28 / 0.18 / 0.17 | −0.17 / +0.04 / +0.12 | 10.0 |
| 120 | 8.15 / 2.96 / 2.04 | −2.04 / +0.46 / +1.78 | 10.0 |
| 310 | 0 / 0 / 0 | exact | 9.6 |
| 640 | 8.63 / 10.41 / 7.03 | −2.48 / +7.03 / −0.19 | 10.0 |
| 900 | 0 / 0 / 0 | exact | 8.8 |
| 1150 | 2.39 / 2.22 / 1.69 | −1.69 / +1.38 / −0.48 | 10.0 |
| 1800 | 0 / 0 / 0 | exact | 9.4 |

At 640 Hz with the 10 × limit, form B meets channels 2 and 3 to within 0.5 dB and gives up channel 1 at −10.4 dB; form C spreads the error as −2.5 / +7.0 / −0.2 dB.

**Observations.**

- *About ten times the buzz drive covers most of the band.* With that limit 83 % of lines meet the target exactly; the remainder are resonance lines, where the exact solution needs up to about $10^{5}$ times the buzz drive (Section 6) and the limit decides the result.
- *Keeping the buzz cross terms is expensive under a limit.* Form A is worse than B in both overshoot and undershoot at every limit (95th-percentile error 7.2 dB against 3.9 dB at 10 ×). Prescribing the cross terms removes the freedom that a limited drive needs.
- *The linear relative residual is asymmetric, and usefully so.* An undershoot costs at most 1 per channel (−10 dB costs 0.81), while an overshoot is unbounded. When the limit binds, form B sacrifices a channel by under-driving it and never overshoots by more than about 1 dB.
- *The dB-balanced residual reduces the worst-channel error by over-testing.* Form C has the smallest worst-channel |dB| but overshoots by more than 3 dB on 4 to 8 % of lines at moderate limits, up to +7 dB. This is the behaviour recorded in the docstring of `band_average`'s `_psd_fit`, which uses the linear relative residual for exactly this reason (an over-test being the more dangerous failure); these results support that choice independently. The dB measure remains the right yardstick for the achievable floor (`achievable_response.py`), where no drive is commanded.
- *Weights decide which channel absorbs the shortfall.* With equal relative weights it is usually the channel whose ratio must change most (channel 1, a five-fold PSD increase). Different weightings were not evaluated.
- *Coupling* (measured for form C). Where the limit binds the drives are essentially fully coherent (median drive coherence 1.00 at limits of 1 and 3 × buzz); lines met exactly between modes sit at 0.4 to 0.8.


# 9. Numerical verification

All formulas were checked against forward finite differences (step $10^{-7}$) using random complex $H$ and random Hermitian positive-definite spectral matrices.

| Case | Quantity | Max \|finite difference − formula\| |
|---|---|---|
| Forward, general $S_{xx}$, 3 × 3 and 4 × 3 | Re, Im, log-magnitude, phase | $3\times10^{-7}$ to $7\times10^{-6}$ |
| Forward, row sum of relative magnitude sensitivity | | 2.000000 for every row |
| Inverse, square 3 × 3 | log-magnitude, phase | $9\times10^{-6}$, $2\times10^{-5}$ |
| Forward, diagonal $S_{xx}$ | log-magnitude ($R_{iq}$) | $5\times10^{-7}$ |
| Forward, diagonal $S_{xx}$ | change from a 29° phase error on any $H_{iq}$ | $4\times10^{-16}$ (round-off) |
| Cross terms, diagonal $S_{xx}$, 5 lines × 3 pairs | $\gamma^2$ and $\theta$ vs. magnitude and phase, rows $i$ and $k$ | $2\times10^{-7}$ |
| Cross terms, all lines and pairs | bound $\lvert\partial\theta/\partial\varphi\rvert \le 1/\gamma$ | holds everywhere |
| Buzz rescale, all lines | $K S^{b}_{xx} K^{H}$ reproduces target diagonals and buzz coherence | diagonals $2\times10^{-13}$ relative, coherence $1\times10^{-13}$, at every line |
| NID law vs. Section 6 algebra, all lines | target diagonals met (no truncation) | $\le 10^{-10}$ dB |
| NID law, response-row phase error | drive change; true-plant response change | $8\times10^{-11}$ relative; $2\times10^{-10}$ dB |
| Drive-limited fit (form B), 4000 vs. 20000 iterations | objective at test lines | unchanged to 4 decimal places; below form A at every line |
| Tall plants (6 × 3, 12 × 3), zero cross terms through pinv | achieved diagonal $= d\,P_{ii}$; total $= N/M$ of target | $5\times10^{-13}$; trace ratio 0.5000 and 0.2500 at every line |

The residuals are at the level expected from the finite-difference step. The inverse formulas were verified for square $H$ only; the tall-$H$ correction in Section 3 was not tested numerically.

# 10. Example: strongly coupled 3 × 3 system with independent drives

**Model.** Three drives and three controls, built by modal superposition of six modes with dense (random, full) mode shapes so that every drive couples strongly into every control:

| Mode | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Frequency (Hz) | 35 | 120 | 310 | 640 | 1150 | 1800 |
| Damping | 1 % | 4 % | 10 % | 1 % | 4 % | 10 % |

Frequency resolution 2 Hz, analysis band 4 to 4096 Hz (sample rate 8192 Hz), equal drive levels $s_1 = s_2 = s_3$.

**Relative sensitivity $R_{iq}$.** Each bracket is one control $i$; its three entries are the sensitivities to drives 1, 2 and 3 (each bracket sums to 2).

| Line (Hz) | Control 1 | Control 2 | Control 3 |
|---|---|---|---|
| 34 (mode 1, 1 %) | [0.23 1.57 0.20] | [0.00 1.57 0.43] | [0.00 1.57 0.43] |
| 80 | [1.36 0.08 0.56] | [0.19 1.57 0.24] | [1.56 0.29 0.15] |
| 120 (mode 2, 4 %) | [1.38 0.06 0.57] | [1.32 0.11 0.56] | [1.38 0.06 0.56] |
| 310 (mode 3, 10 %) | [1.47 0.03 0.50] | [0.84 0.21 0.95] | [1.41 0.09 0.49] |
| 640 (mode 4, 1 %) | [0.95 1.04 0.01] | [0.94 1.05 0.01] | [0.94 1.04 0.02] |
| 900 | [1.48 0.51 0.01] | [0.85 1.11 0.05] | [0.46 1.11 0.43] |
| 1150 (mode 5, 4 %) | [0.64 0.53 0.83] | [0.37 0.63 1.00] | [0.31 0.54 1.14] |
| 1800 (mode 6, 10 %) | [1.26 0.46 0.28] | [0.67 1.09 0.24] | [0.61 0.35 1.04] |

**Observations.**

- *At a lightly damped, isolated resonance* one drive dominates ($R \approx 1.5$–$1.6$), and it is the **same drive for every control** (34 Hz: drive 2 for all three controls). A single mode's shape decides which drive excites it, so near that mode the corresponding FRF column carries most of the sensitivity.
- *Where modes overlap or damping is high* (1150 Hz) the sensitivity is spread across the drives and the largest $R$ is near 1, so magnitude errors are diluted roughly by half.
- *At no line in this model did any $R_{iq}$ exceed 1.8.* The largest observed was about 1.6, so a 1 % FRF magnitude error never produced more than about a 1.6 % error in a control PSD.
- Above the last mode (roughly 2 to 4 kHz) the response is spread more evenly over the drives; statistics over the full band are therefore weighted toward this well-shared region and should be read with that in mind.

# 11. Implications for closed-loop random control

- **Open-loop prediction with independent drives** (buzz-type tests, $S_{yy} = H\,S_{xx}\,H^{H}$ with diagonal $S_{xx}$): FRF *phase* errors do not matter for the control diagonals. Only magnitude errors matter, weighted by $R_{iq}$, and the effect is at most a factor of 2 in percentage terms.
- **The control update** $S_{xx} = H^{+} S_{yy} H^{+H}$ with a fully specified $S_{yy}$ (cross terms from buzz, nearly independent drive or optimal diagonal methods) generally produces a **non-diagonal** $S_{xx}$. The inverse sensitivities of Section 3 then apply, and FRF phase errors re-enter through $c_{jpq}$. Their size scales with $G = H^{+}$, so they are largest at poorly conditioned lines.
- The phase insensitivity of Section 4 is therefore a property of the forward prediction with independent drives, not of the control update.
- **Cross terms from an independent-drive test** (Section 5): drive-side (column) phase errors do not affect them at all, response-side (row) phase errors shift the cross-spectrum phase one for one, and individual-entry errors matter most where coherence is low. Specified cross-term phase should be trusted only above a coherence threshold.
- **Rescaling buzz diagonals** (Section 6): changing the ratios between control channels requires coupled drives, and near resonances it requires drive power that grows with cond($H$), whatever is done with the cross terms. Targets there should stay close to the buzz ratios or be met approximately under a drive limit.
- **Nearly independent drive** (Section 7): the same rescale with model-chosen buzz levels. It does not avoid the cost at resonances, often returns fully coherent drives on strongly coupled plants, is immune to response-channel phase errors, and is sensitive to drive-side FRF errors at ill-conditioned lines.
- **Under a drive limit** (Section 8): leave the cross terms free and fit the diagonals with a linear relative residual. It under-drives rather than over-tests when the limit binds; a dB residual spreads the error but over-tests by up to 7 dB.
- **More controls than drives** (Section 12): the pseudo-inverse fits target cross terms as well as diagonals, so zero cross terms under-drive by about $10\log_{10}(M/N)$ dB on average; optimize the drive on the diagonal error directly and derive the target from it.

**Suggested next steps.** Evaluate the effect of channel weights in the Section 8 fit. Plot $R_{iq}$ across the full band for the example system, and evaluate the inverse sensitivities of the $S_{xx}$ diagonals on the same system, with realistic FRF magnitude and phase errors from H1/H2/Hv estimation at the averaging settings of interest.

# 12. More controls than drives: cross terms as a lever on the diagonal

Sections 6 to 8 assume square $H$, where each target $S_{yy}$ corresponds to exactly one drive. With more control channels than drives ($M > N$) the situation changes.

**The pseudo-inverse fits the whole target.** For tall $H$ of full column rank, the pseudo-inverse drive $X = H^{+} S H^{+H}$ is the least-squares fit of the *entire* $M \times M$ target $S$, cross terms included:

$$X = \arg\min_{X}\ \bigl\lVert H X H^{H} - S \bigr\rVert_{F}, \qquad S^{\text{achieved}}_{yy} = P\,S\,P, \quad P = H H^{+}$$

where $P$ is the orthogonal projector onto the range of $H$. The achieved diagonal is $\operatorname{diag}(P S P)$, which depends on the target's cross terms. The cross terms are therefore a genuine lever on the diagonal error: every cross-term equation competes with the $M$ diagonal equations in the fit, and there are $M(M-1)$ real cross-term equations against $M$ diagonal ones.

**The lever is redundant.** Whatever cross terms are chosen, the result is some drive $X$. The drive is an $N \times N$ Hermitian matrix: $N$ real diagonal entries (the drive PSDs) and $N(N-1)/2$ complex entries above the diagonal (the rest are their conjugates), so $N + N(N-1) = N^{2}$ real degrees of freedom. The $M(M-1)$ real cross-term entries of the target collapse onto those $N^{2}$, so the best that any choice of target cross terms can achieve is the best over $X$ directly. Matching the diagonals is $M$ real equations, $S_{yy}(i,i) = d_i$, so the useful count is $N^{2}$ unknowns against $M$ equations:

- $N^{2} \ge M$: the count allows every diagonal to be matched. The rigs in use are well inside this regime: 6 drives and 8 controls give 36 against 8, and 12 drives and 48 controls give 144 against 48.
- $N^{2} < M$: the diagonals cannot in general all be matched, whatever is done.

With independent drives $X$ is diagonal and there are only $N$ unknowns, which would need $N \ge M$, never true when there are more controls than drives. The $N(N-1)$ cross-term unknowns of the drive are what make up the difference, so coupled drives, and the target cross terms that select them, are what allow a tall system to match its diagonals. For $N = 1$, $M = 2$ (the example below) there is 1 unknown against 2 equations: a single drive fixes the ratio of the two responses at $|H_{11}|^{2} : |H_{21}|^{2}$, and the target $[1,\ 1]$ was reachable only because $H = [1;\ 1]$ gives $1 : 1$.

**Why the count is not enough.** $N^{2} \ge M$ is necessary, not sufficient, and in practice many diagonal combinations are out of reach even when it holds. Three things restrict the reachable set.

1. *Linear relations between responses (tall $H$).* Every response realization lies in the range of $H$, so there are $M - N$ independent relations $c^{H} Y = 0$ that hold whatever the drive. Each one bounds the rms amplitudes $\sqrt{d_i}$ in triangle fashion, $|c_i|\sqrt{d_i} \le \sum_{k \ne i} |c_k| \sqrt{d_k}$ (Minkowski's inequality). The simplest case is $N = 2$, $M = 3$:
   $$H = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \qquad y_3 = y_1 + y_2 \;\Rightarrow\; \bigl|\sqrt{d_1} - \sqrt{d_2}\bigr| \le \sqrt{d_3} \le \sqrt{d_1} + \sqrt{d_2}$$
   Here $N^{2} = 4 \ge 3$, yet the three rms amplitudes must be able to form a triangle. The target $(1,\ 1,\ 1)$ is reachable; $(1,\ 0.1,\ 0.1)$ is not, since $1 > 0.32 + 0.32$: control 1 cannot be large while controls 2 and 3 are both small, because $y_1 = y_3 - y_2$. No drive, of any size or coherence, gets around this.
2. *The drive must be positive semidefinite.* The reachable diagonals are sums of patterns $|(H x)_i|^{2}$ over drive vectors $x$, which form a convex cone that is generally smaller than the positive orthant; item 1 is one visible part of its boundary. `achievable_response.py` tests whether a target lies inside this cone. A target outside it has a certificate: weights $w$, some negative, with $H^{H} \operatorname{diag}(w)\, H \succeq 0$ and $w^{T} d < 0$.
3. *The effective rank is lower than $N$.* A square $H$ can in principle reach any positive diagonal, but Section 6 shows the cost grows with conditioning, and the pseudo-inverse cutoff and the drive limits discard the expensive directions. What matters is then the effective rank $N_{\text{eff}}$, not $N$. At a lightly damped resonance $N_{\text{eff}} \approx 1$: every drive produces the mode shape, the diagonal ratios are fixed near $\varphi_i^{2}$, and the count becomes $N_{\text{eff}}^{2} = 1$ against $M$, so almost every combination is out of reach. This is the buzz ratio $0.1 : 1 : 0.3$ of Section 6 again.

The full condition is therefore: $N^{2} \ge M$ (the count), the target inside the achievable cone (the structure: the triangle limits for tall $H$ and positive semidefiniteness), and the cost of reaching it within the drive limit (the conditioning). Near modes the effective rank collapses and the cone narrows toward the single direction of the mode shape.

**Zero cross terms under-drive by a predictable amount.** For a diagonal-only target $S = \operatorname{diag}(d)$ passed through the pseudo-inverse,

$$S^{\text{achieved}}_{yy}(i,i) = \sum_{k} |P_{ik}|^{2}\, d_k$$

For a flat target $d_k = d$ this is $d\,P_{ii}$, where $P_{ii} \le 1$ is the leverage of channel $i$. Every channel comes out low, and the total is $N/M$ of the target: $-3$ dB for $M = 6,\ N = 3$ and $-6$ dB for $M = 12,\ N = 3$. A match-trace correction restores the total but not the distribution, which follows the leverages.

*Example* ($M = 2$, $N = 1$). One drive moves both responses equally, $H = [1;\ 1]$, so

$$P = H H^{+} = \tfrac12 \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$$

The target diagonal is $[1,\ 1]$ in both cases; only the cross term differs.

| Target cross term | $S$ | $P S P$ | Achieved diagonal |
|---|---|---|---|
| 0 (incoherent) | $\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ | $\tfrac12 \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ | 0.5, 0.5 (3 dB low) |
| 1 (coherent, in phase) | $\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ | $\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ | 1, 1 (exact) |

A single drive can only produce fully coherent, in-phase responses. Asked for zero cross terms, the pseudo-inverse fits the cross terms along with the diagonal and splits the difference, leaving the diagonal at $N/M = 1/2$ of the target. Asked for the cross terms the system can deliver, it meets the diagonal exactly.

**Buzz cross terms are partly reachable.** The unscaled buzz $H H^{H}$ lies entirely in the range of $H$, but the diagonal rescale $T S^{b}_{yy} T$ does not preserve that range when $M > N$, so part of the rescaled target is out of reach and is lost in the projection.

**Test.** The modal model of Section 10 was extended to tall plants with $N = 3$ drives and random mode shapes, with a flat target at the geometric mean of the buzz diagonals (4 Hz lines, 4 to 4096 Hz, pseudo-inverse cutoff $10^{-3}$). Four drives were compared: the pseudo-inverse of the buzz-coherence target; the pseudo-inverse of the diagonal-only target; and the drive optimized directly on the diagonal error, with the linear relative residual and with the dB-balanced residual of Section 8 (no drive limit).

| Plant | Target outside reach of $H$ (buzz / diagonal-only) | pinv, buzz cross terms | pinv, zero cross terms | Optimized drive, linear | Optimized drive, dB-balanced |
|---|---|---|---|---|---|
| 3 × 3 (square) | 0 % / 0 % | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 6 × 3 ($N^2 = 9 \ge 6$) | 18 % / 71 % | 1.62 / 10.4 | 5.91 / 10.2 | **0.45** / 6.6 | 0.49 / 3.7 |
| 12 × 3 ($N^2 = 9 < 12$) | 42 % / 87 % | 5.27 / 8.3 | 12.0 / 14.2 | 5.92 / 10.5 | 4.43 / 6.7 |

Entries are the worst-channel error per line in dB, median / 95th percentile over the band; "outside reach" is the median fraction of the target's Frobenius norm removed by the projection $P$. Worst overshoot: buzz cross terms 3.0 dB (6 × 3) and 3.8 dB (12 × 3); zero cross terms none; linear optimized 1.3 and 2.1 dB; dB-balanced 8.2 and 9.5 dB. Worst-line values for the optimized drives are not quoted because the unconstrained optimizer had not fully converged at the most ill-conditioned lines.

**Observations.**

- *Zero cross terms are the worst choice for a tall system.* The diagonal-only target lost 71 % (6 × 3) and 87 % (12 × 3) of its norm in the projection and under-drove every channel, as the leverage formula predicts.
- *Buzz cross terms do much better* because most of the buzz structure is reachable, but the tails reach 8 to 10 dB with overshoots of 3 to 4 dB.
- *Optimizing the drive directly is best when $N^{2} \ge M$:* a median of 0.45 dB against 1.6 dB with buzz cross terms for 6 × 3. When $N^{2} < M$ (12 × 3) every method has a floor of several dB.
- *The linear and dB residuals trade as in Section 8.* The dB-balanced fit has the smaller worst-channel error but overshoots by 8 to 10 dB; the linear fit overshoots by at most about 2 dB.
- *Diagonal congruence has even fewer knobs on a tall plant.* $X \leftarrow D X D$ offers $N$ gains to correct $M$ channels, so on a tall plant the congruence laws depend heavily on the cross terms of their startup drive.

**Practical consequence.** For $M > N$, do not choose the cross terms and then invert: optimize the drive directly on the diagonal error (the `optimal_diagonal` SDP, `achievable_response.py`, `band_average`'s `_psd_fit`, Pareto equation (2)). Where a pseudo-inverse-based closed loop needs a full target, derive one from the optimal drive: $Y = H X^{*} H^{H}$ lies in the range of $H$, so the pseudo-inverse reproduces $X^{*}$ exactly. Pareto equation (5) is a refined form of the same idea.

## 12.1 Picturing the reachable diagonals

At each frequency line the plant fixes two things: which diagonals can be reached at all (the cone of item 2 above) and how much drive each one costs (the conditioning of item 3). In brief:

- *The cone: which diagonals are reachable.* Every valid drive is a positive semidefinite matrix, and every such matrix is a sum of rank-one patterns, $S_{xx} = \sum_k x_k x_k^{H}$. Each $x_k$ is one fully coherent drive vector: one amplitude and phase per shaker. One pattern produces the response diagonal $d_i = |(H x_k)_i|^{2}$, and a general drive produces a sum of such diagonals with positive weights. The reachable diagonals are therefore all positive combinations of the patterns $|(Hx)_i|^{2}$, which form a convex cone. If two diagonals can be reached, so can any positive mix of them, and scaling a reachable diagonal up or down keeps it reachable; a diagonal outside the cone cannot be reached at any drive level. For square invertible $H$ the cone is every positive diagonal. For tall $H$ it is smaller, and its edges come from the fixed linear relations between the responses, such as the triangle rule of item 1.
- *Conditioning: what a reachable diagonal costs.* Inside the cone, reaching a diagonal can still take a great deal of drive. Near a lightly damped mode every drive vector produces nearly the same response pattern, the mode shape, so $H$ is nearly rank 1 and cond($H$) is large. Diagonals close to the mode-shape pattern are cheap. Any other diagonal needs drives that cancel each other's excitation of the mode, and the cost grows with cond($H$): for the Section 6 target, 8.3 times the buzz drive at 310 Hz (cond 15) but 185,000 times at 34 Hz (cond 4100). Drive limits and pseudo-inverse cutoffs discard the expensive directions, so in practice only the cheap part of the cone is available.

The specification is a single point. The recurring tension between what the diagonal specification asks for and what the system allows is the distance between that point and the region the plant reaches cheaply. For two or three controls this can be drawn (`reachable_viz.py`).

The figures use the minimum drive power that produces a given diagonal $d$,

$$c(d) = \min_{S_{xx} \succeq 0}\ \operatorname{tr}\,S_{xx} \quad \text{subject to} \quad \operatorname{diag}\bigl(H S_{xx} H^{H}\bigr) = d$$

computed with $S_{xx} = L L^{H}$ and checked against the dual lower bound $\max_{w}\ w^{T} d \,/\, \lambda_{\max}\bigl(H^{H} \operatorname{diag}(w)\, H\bigr)$. If no $S_{xx}$ satisfies the constraint, $d$ is outside the cone. The computation reproduces Section 6 (8.3 times the buzz drive at 310 Hz and 185,000 times at 34 Hz for the diagonals-only drive) and the triangle rule of item 1 for the three test targets there.

**Two controls (Figures 1a to 1c).** Figures 1a and 1b have two drives and Figure 1c one. The axes are the two response auto-spectra, and the shaded region is everything reachable with unit drive power, $\operatorname{tr}\,S_{xx} \le 1$. Its edge in each direction $w$ is the point $|(H u)_i|^{2}$, where $u$ is the top eigenvector of $H^{H} \operatorname{diag}(w)\, H$. A specification is a ray from the origin: the ratio between the controls decides whether it is reachable, and the level only scales the drive. Where the ray leaves the region is the most response one unit of drive can buy in that ratio. The square marks the buzz ($S_{xx} = I/N$).

*Well conditioned* (cond 1.9, the contrast case of Section 3). The region is broad: every ratio is reachable at similar cost. Equal levels need 1.18 units of drive per unit level.

![Figure 1a. Well-conditioned 2 × 2 plant: every ratio is reachable at similar cost.](reachable_2ctrl_a.png){width=55%}

*Ill conditioned* (cond 99, the Section 3 example). The region collapses to a sliver along the direction the structure favours. Equal levels lie inside the sliver and are cheap, 0.63 units per unit level, cheaper than the incoherent buzz because the drives work together. A ratio of 10:1 lies far outside the sliver. It is still reachable, because $H$ is square and invertible, but only with a drive many times larger. This is the shape behind the fragility of Sections 3, 6 and 7.

![Figure 1b. Ill-conditioned 2 × 2 plant: the unit-drive region is a sliver along the favoured direction.](reachable_2ctrl_b.png){width=55%}

*One drive, two controls.* The region is a line. Only the ratio $|H_{11}|^{2} : |H_{21}|^{2}$ can ever be produced, at any drive power; this is the $N = 1$, $M = 2$ count above.

![Figure 1c. One drive and two controls: only one ratio is reachable, at any drive power.](reachable_2ctrl_c.png){width=55%}

**Three controls (Figures 2a to 2c).** Each point of the triangle is a target *shape*, written as the ratios of the target to the buzz diagonals, $r_i = d_i / S^{b}_{yy}(i,i)$, scaled to sum to 1. The buzz itself is the centre, and a corner is a target that raises one control alone. The colour is the minimum drive power for a target whose ratios average 1, relative to the buzz drive ($\operatorname{tr}\,S_{xx} = N$). For a target at another level, add $10 \log_{10}$ of its mean ratio: the Section 6 target (ratios 5, 0.5 and 1.67, mean 2.39) adds 3.8 dB. Grey shapes cannot be reached by any drive. All three panels use the 3-control model of Section 6: Figures 2a and 2b with all three drives (3 controls, 3 drives) and Figure 2c with drives 1 and 2 only (3 controls, 2 drives).

*310 Hz, three drives* (cond 15). A broad, shallow bowl around the buzz. The Section 6 target is 5.4 dB up its side, 9.2 dB (8.3 times) with the level added.

![Figure 2a. 310 Hz, three drives: a shallow bowl around the buzz.](reachable_3ctrl_a.png){width=55%}

*34 Hz, three drives* (cond 4100, mode 1). Only a narrow valley is cheap: the shapes the dominant mode produces by itself. That is why most of the triangle is yellow. Only 4 % of the shapes cost less than 20 dB more than the buzz, 85 % cost more than 40 dB, the median is 52 dB, and the most expensive reach 63 dB (the colour scale stops at 60 dB). At a lightly damped resonance almost any change of shape from the mode's own costs $10^{4}$ to $10^{6}$ times the buzz drive. The Section 6 target is off the valley, at 48.9 dB plus 3.8 dB, which is the 185,000 times of Section 6. Every shape is still reachable, as for any invertible $H$, but the drive is spent cancelling the mode. The valley is narrower than the plotting grid, so its fine structure is approximate and contours below 20 dB are not drawn.

![Figure 2b. 34 Hz, three drives (mode 1): only the mode-shape valley is cheap.](reachable_3ctrl_b.png){width=55%}

*310 Hz, drives 1 and 2 only* (3 controls, 2 drives). Most of the triangle is now grey: these shapes are outside the cone and no drive of any size or coherence reaches them. The black line is the cone's edge, found by bisection along rays from the buzz. The Section 6 target lies just inside, at 6.2 dB plus 3.8 dB, 10 times the buzz drive compared with 8.3 times with all three drives.

![Figure 2c. 310 Hz, two drives: grey shapes are outside the cone and unreachable at any drive power.](reachable_3ctrl_c.png){width=55%}

**Reading a specification against the picture.** Place the specification at each line. Inside the cheap region near the buzz, any reasonable law meets it. On a steep side, the specification is reachable but the drive cost, and with it the sensitivity of Sections 3 and 6, rises quickly; a drive limit turns this into an error floor (Section 8). In the grey, no law reaches it and the residual is set by the plant, not the control. Near a resonance the cheap region shrinks toward the mode-shape valley, which is why diagonal specifications that are flat across a mode are the hardest to meet. With more than three controls the shape space cannot be drawn whole; Section 12.2 shows the pictures that replace it.

## 12.2 Picturing more controls than drives

The triangle pictures of Section 12.1 cannot show a realistic tall plant. With $N$ drives, any $N$ controls whose rows of $H$ are independent can be set to any levels: with $H_k$ those $N$ rows, the drive $X = H_k^{+} \operatorname{diag}(d)\, H_k^{+H}$ meets them exactly, whatever it costs. The limits of a tall plant therefore appear only in groups of more than $N$ controls: at least 7 controls together on the rig with 6 drives and 8 controls, and at least 13 together with 12 drives and 48 controls. A picture of two or three controls can show a tall plant only when it has one or two drives, as in Figures 1c and 2c.

For a real rig the useful pictures are laid out by channel and frequency instead. Figures 3 to 5 show three of them for the plant of Section 12 with 6 controls and 3 drives, and the same flat target at the geometric mean of the buzz diagonals. They are computed with `achievable_response.py` (`tall_viz.py`), and need only $H$ and the specification, so they can be made before a test.

**Where the specification cannot be met (Figure 3).** Each cell is the best achievable level of one channel at one line, relative to its target, from the dB least-squares solution of `achievable_response.py`: blue is under, red over, white met. Every coloured cell is error that no control law can remove. Here the conflict lies below about 300 Hz, where channel 3 is held 3 to 10 dB under its target while channels 2 and 5 sit 1 to 3 dB over. Above 300 Hz most lines are met to within about 1 dB.

![Figure 3. Best achievable level of each control channel relative to its target, 6 controls and 3 drives. Dotted lines mark the natural frequencies.](tall_map.png){width=100%}

**How the floor compares with real laws, and why (Figure 4).** The upper panel shows the worst-channel error of the best possible drive (the minimax floor), of the pseudo-inverse with buzz and with zero cross terms, and (dashed) of the converged `optimal_diagonal` objective. The lower panel shows the singular-value ratios of $H$ and the minimum drive power that reaches the best achievable diagonal.

- *The gap between a law and the floor is error a better law could recover; the floor itself is not.* Over the band the floor has a median of 0.34 dB and a 95th percentile of 3.0 dB. The pseudo-inverse has medians of 1.6 dB with buzz cross terms and 5.9 dB with zero cross terms (Section 12).
- *The floor is about 3 dB at every line below 100 Hz and peaks at 5.5 dB at 208 Hz,* although $N^{2} = 9 \ge 6$ allows a match by counting. The limit is the cone (item 2 of Section 12). Below the first modes the plant responds quasi-statically: $H$ changes in scale but hardly in shape, so the same cone, and the same floor, apply at every line.
- *A law that optimizes the diagonal need not reach the floor.* The dashed curve is the converged answer of `optimal_diagonal`'s objective, $\lVert \operatorname{diag}(H X H^{H}) - d \rVert^{2}$, which for this flat target is the linear relative measure of Section 13, point 5. It is computed with an exact FRF and without the law's drive-coherence cap (`optdiag_vs_floor.py`; the law itself needs cvxpy and was not run). As in the law, lines whose buzz solution already misses by less than 1 dB keep it, which causes the small step near 1.5 to 1.8 kHz. Above about 300 Hz it tracks the floor; over the whole band it is within 0.5 dB of the floor on 80 % of lines, with a median gap of 0.11 dB. Below 300 Hz, where the floor is 3 to 5.5 dB, it sits 3 to 6 dB above it (5.8 dB against 3.0 dB at 36 Hz, 11.2 dB against 5.5 dB at 208 Hz). The reason is the error measure, not the optimizer. The floor is the best *worst channel*, reached by spreading the shortfall over several channels by about ±3 dB. The linear relative measure instead puts the whole shortfall on the conflicting channel as an under-test: at 36 Hz channel 3 is 5.8 dB low and every other channel is within 0.5 dB, and over the whole band it never over-tests by more than 0.7 dB. The real law would do somewhat worse than the dashed curve: the uncapped optimum exceeds its default drive-coherence cap of 0.95 on 79 % of lines, and by default the law does not correct for FRF error from the measured response.
- *The singular values show the effective rank.* Where $\sigma_2/\sigma_1$ and $\sigma_3/\sigma_1$ fall toward −40 dB (36, 120 and 640 Hz) the plant is nearly rank 1, and even the best compromise needs 25 to 50 dB more drive than the buzz. With a drive limit the floor at those lines would be higher.

![Figure 4. Upper: worst-channel error of the best achievable drive (minimax floor), of two pseudo-inverse drives, and of `optimal_diagonal`'s objective at convergence (no coherence cap, exact FRF). Lower: singular-value ratios of $H$, and the minimum drive power for the best achievable diagonal.](tall_curves.png){width=100%}

**Which channels are in conflict (Figure 5).** At a single line, bars show each channel's error for the two pseudo-inverse drives and for the best achievable drive. The best drive spreads the shortfall over several channels, where the pseudo-inverse leaves it on a few: at 36 Hz the pseudo-inverse with buzz cross terms leaves channel 3 nearly 19 dB under, where about 5 dB is possible. The bars are the dB least-squares solution, which trades a slightly larger worst channel for a smaller rms error, so at 208 Hz a bar reaches −8.6 dB although the minimax floor is 5.5 dB.

The dual certificate of Section 12 names the conflicting group exactly. At 12, 36 and 100 Hz it was found with weights close to $w = (0,\ 0.16,\ -0.98,\ 0.03,\ 0.09,\ -0.04)$ and $H^{H} \operatorname{diag}(w)\, H \succeq 0$, so that every drive satisfies

$$0.98\, S_{yy}(3,3) + 0.04\, S_{yy}(6,6) \le 0.16\, S_{yy}(2,2) + 0.09\, S_{yy}(5,5) + 0.03\, S_{yy}(4,4)$$

Channel 3 cannot be raised without raising channels 2 and 5 with it, which is the pattern of Figure 3, and the flat target ($w^{T} d < 0$) breaks the inequality. To meet such a specification, relax channel 3, move it, or add a drive that reaches it without exciting channels 2 and 5. (At 208 and 900 Hz the search found no certificate, so none is claimed there.)

![Figure 5. Error per channel at three lines for the pseudo-inverse with zero and with buzz cross terms, and for the best achievable drive. The floor in each title is the minimax floor.](tall_bars.png){width=100%}

# 13. Cross-term selection for a given diagonal specification

This section draws the report together into general guidance on choosing the cross terms of $S_{yy}$ once the diagonal is specified. It rests on the results of Sections 3 to 8 and on the documented behaviour of the random control laws in `control_laws/law_set/random/`. The optimal-diagonal, Pareto and Broyden laws were not run on the 3 × 3 system; statements about them come from their documentation.

**1. Choosing the cross terms is choosing the drive, and on a tall or drive-limited system it is also choosing the diagonal error.** A diagonal-only specification leaves $M(M-1)/2$ complex cross terms free, and each law is a rule for filling them. Through $S_{xx} = H^{+} S_{yy} H^{+H}$ each completed target maps to a drive. What the choice does to the diagonal depends on the plant.

- *Square, invertible $H$, drive not limited.* The map is one to one, $S_{xx} = H^{-1} S_{yy} H^{-H}$, and every choice meets the diagonal exactly. The cross terms decide only the drive: its power, its coherence and its sensitivity to FRF errors.
- *Tall $H$ ($M > N$).* The pseudo-inverse fits the whole target, cross terms included, and the achieved diagonal is $\operatorname{diag}(P S P)$ (Section 12). The cross terms therefore set the diagonal error directly. In the 2 × 1 example of Section 12, zero cross terms leave both channels 3 dB low and coherent cross terms meet them exactly. On the 6 × 3 plant the median worst-channel error was 5.9 dB with zero cross terms and 1.6 dB with buzz cross terms. The effect is limited to the $N^{2}$ real degrees of freedom of the drive, so no cross-term rule does better than optimizing the drive directly (point 7).
- *Square $H$ with a truncated pseudo-inverse or a binding drive limit.* Truncation discards the expensive directions, so $H$ behaves as if it were rank-deficient, like the tall case; Section 7 found misses of up to 26 dB at ill-conditioned lines from truncation alone. A binding limit makes the exact drive unavailable. Either way the cross terms affect the diagonal error: at 10 times the buzz drive the 95th-percentile error was 7.2 dB with buzz cross terms and 3.9 dB with free cross terms (point 4).

The laws fill the cross terms in four ways:

| How the cross terms are set | Laws | What is fixed or optimized |
|---|---|---|
| Taken from a measurement | buzz (`buzz_control`, the `optimal_diagonal` baseline, `band_average` with buzz) | Response coherence and phase of the survey; Section 6, $T S^{b}_{yy} T$ |
| Taken from the model | nearly independent drive; forcefinder's $H H^{H}$ | Response coherence and phase produced by independent drives through $H$; Section 7 |
| Optimized | minimum drive (Smallwood, Musella), `optimal_diagonal` SDP, Pareto, drive-limited least squares | Drive energy, diagonal error, or a trade-off between them; Section 8 |
| Not chosen, carried by feedback | match-trace, diagonal congruence, Broyden | Drive coherence of the startup solve is preserved ($X \leftarrow D X D$); response cross terms evolve |

The last row is the counterpart of buzz and the nearly independent drive. Those apply a real diagonal congruence on the *response* side and preserve response coherence; the congruence laws apply it on the *drive* side and preserve drive coherence. A response-side rescale $T$ corresponds on the drive side to the similarity $K = H^{-1} T H$, which is not a congruence.

**2. The choice matters little between modes and a great deal at resonances.** Between modes, where cond($H$) is about 10 to 20, buzz, nearly independent and minimum-energy drives differ in power by at most about 1.7 times (Sections 6 and 7; for example 6.2, 8.8 and 10.5 times the buzz drive at 900 Hz), so any reasonable rule serves. At a lightly damped resonance $H$ is nearly rank 1, and the only response the structure produces cheaply is the mode shape, with coherence near 1 and the mode's phase. Cross terms or diagonal ratios that depart from it cost drive in proportion to cond($H$). The right cross terms near a resonance are those of the dominant mode; buzz and the nearly independent drive come close to them because they derive from what the structure does.

**3. Low energy and independence are in tension.** The minimum-energy drive was rank 1, fully coherent, at every line tested (Section 6), and the nearly independent drive returned fully coherent drives at many lines (Section 7); the law's documentation reports the same on the RC plate and the rig with 6 drives and 8 controls. On a strongly coupled plant, coupled drives should be expected whichever rule is used, and a coherence cap should be applied deliberately rather than independence assumed.

**4. Prescribed cross terms are free only while the drive limit is slack.** With drive to spare, inheriting the buzz cross terms costs nothing. Once the limit binds, fixing them costs accuracy: at 10 times the buzz drive the 95th-percentile worst-channel error was 7.2 dB with the buzz cross terms against 3.9 dB with free cross terms (Section 8). This is the central point of the Pareto formulation: the cross terms affect the residuals as well as the energy. The practical rule is to inherit cross terms where the exact solution is cheap and free them where it is expensive, which is close to what `optimal_diagonal_control` does with its buzz baseline and targeted SDP refinement.

**5. The error measure matters as much as the cross terms.** Wherever the diagonals cannot all be met (a tall plant, a binding drive limit, a target outside the cone), the error measure decides which channels absorb the shortfall, and in which direction. With $r_i = a_i / d_i$ the ratio of achieved to target PSD, three measures are in use:

- *Absolute linear,* $\sum_i (a_i - d_i)^{2} = \sum_i d_i^{2}\,(r_i - 1)^{2}$. Each channel is weighted by the square of its own level, so a channel 20 dB below another counts $10^{-4}$ as much. This is the measure behind the plain pseudo-inverse fit of a full target (the Frobenius fit of Section 12), and behind any error summed in engineering units. It protects the large channels and lets the small ones go.
- *Linear relative,* $\sum_i (r_i - 1)^{2}$ (form B of Section 8, `band_average`'s `_psd_fit`). Every channel counts equally whatever its level, but the penalty is asymmetric: an under-test costs at most 1 however deep, while an over-test grows without bound.
- *dB (logarithmic),* $\sum_i (\ln r_i)^{2}$ (form C of Section 8), or its minimax form $\max_i |\ln r_i|$ (`achievable_response.py`). Independent of level and symmetric: −10 dB costs the same as +10 dB.

For small errors the two relative measures agree, because $r - 1 \approx \ln r$. They separate as the errors grow:

| Achieved / target | −10 dB | −3 dB | −1 dB | +1 dB | +3 dB | +10 dB |
|---|---|---|---|---|---|---|
| Linear relative, $(r-1)^{2}$ | 0.81 | 0.25 | 0.042 | 0.067 | 0.99 | 81 |
| dB, $(\ln r)^{2}$ | 5.30 | 0.48 | 0.053 | 0.053 | 0.48 | 5.30 |

The linear relative measure penalizes an over-test 1.6 times more than an equal under-test at ±1 dB, 4 times more at ±3 dB and 100 times more at ±10 dB. On lines that are nearly met the two relative measures behave alike; they differ only where large errors cannot be avoided, at the resonance and drive-limited lines where the choice of cross terms also matters.

*Example: a large and a small channel.* One drive moves two controls equally ($H = [1;\ 1]$), and the targets are 1 and 0.01, 20 dB apart. The drive sets only a common level, so at least one channel must miss (`error_measures.py`):

| Measure | Channel 1 (target 1) | Channel 2 (target 0.01) |
|---|---|---|
| Absolute linear | −3 dB | +17 dB |
| Linear relative | −20 dB | 0 dB |
| dB, sum of squares or minimax | −10 dB | +10 dB |

The absolute measure protects the large channel and over-tests the small one by 17 dB. The linear relative measure will not over-test, and sacrifices the large channel. The dB measure splits the error evenly in dB and over-tests the small channel by 10 dB.

**Practical consequences.**

- *For reporting error,* use dB. Test tolerances are usually stated in dB per line (for example ±3 dB) and do not depend on the line's level. The dB measure also defines the reachable floor in `achievable_response.py`, where nothing is commanded.
- *For commanding a drive,* the linear relative measure is the safer choice. When the limit binds it under-drives, and in Section 8 it never over-tested by more than about 1 dB, whereas the dB residual over-tested by up to 7 dB. An over-test can damage the article; an under-test only fails the test.
- *Avoid absolute measures in the fit itself.* They let low-level channels, and low-level lines such as the valleys between modes, drift by many dB. An absolute measure belongs only where the quantity itself is absolute, such as the overall rms level, which is dominated by the largest lines.
- *Any law that optimizes the cross terms inherits the asymmetry of its residual.* The weights $w_i$ shift which channel absorbs the shortfall. The dB fit behaves like the linear relative fit with weights $1/r_i^{2}$, which raises the weight of under-driven channels; that is the mechanism of its over-tests.

**6. Robustness depends on where $H$ enters.**

| Law type | Effect of FRF errors |
|---|---|
| Laws that invert $H$ (buzz, nearly independent drive, SDP solutions applied through $H^{+}$) | Sensitivity scales with $H^{+}$ (Section 3) and is largest where the drives are most coupled; drive-side FRF errors of 1° gave up to 23 dB at resonance lines (Section 7) |
| Buzz | Cross-term phase is unreliable at low coherence (Section 5), though such terms carry little energy; the survey is taken at system-identification level, so its noise and any nonlinearity are carried into the target |
| Nearly independent drive | Exactly immune to response-channel phase errors, because the target and the inverse use the same $H$ (Section 7) |
| Diagonal congruence and Broyden | Use $H$ only as a direction and never invert it in the loop; Broyden learns the sensitivity from measurement. Most tolerant of FRF error, but they refine only the cross terms they started from |

**7. With more controls than drives, optimize the drive, not the cross terms.** The achievable diagonals form a proper convex cone (`achievable_response.py`), and no cross-term rule reaches outside it. Through the pseudo-inverse, zero cross terms under-drive every channel (total $N/M$ of the target) and buzz cross terms are only partly reachable; optimizing the drive directly on the diagonal error was best whenever $N^{2} \ge M$ (Section 12). The reachable floor and the drive cost should be checked line by line before a law is blamed for the error.

**Recommended procedure.** The procedure has two stages with different jobs. Stage 1 uses the model to decide the *shape* of the drive: its cross terms, its coherence and what it costs. Stage 2 uses measurements to correct the *levels*, and absorbs everything the model gets wrong.

*Stage 1: per-line solve (model-based; at startup and when re-seeded).*

1. For each line, compute cond($H$), the achievable floor and the drive required to meet the target exactly (the minimum drive power $c(d)$ of Section 12.1).
2. Where that drive is within the limit and $H$ is square, use buzz or nearly independent cross terms, according to whether the measurement or the model is more trusted. With more controls than drives, optimize the drive on the diagonal error directly.
3. Where the exact drive exceeds the limit, free the cross terms and fit the diagonals under the limit with the linear relative residual (Section 8). With equal relative weights, the channel whose ratio must change most takes the shortfall; raise the weights of channels that must be protected. Expect nearly fully coherent drives where the limit binds. Record the remaining error at each line as that line's floor. Because the fit returns an exact solution wherever the limit is slack, items 2 and 3 can also be run as one: use the drive-limited fit everywhere, started from the item 2 drive. This avoids a hard switch between neighbouring lines.

The output of Stage 1 is a starting drive $X_0$ at each line and a list of lines whose floor exceeds the tolerance.

*Stage 2: feedback (measurement-based; every control cycle).*

4. Correct the drive from the *measured* diagonals by diagonal congruence, $X \leftarrow D X D$, with the gains chosen from the measured log error. The sensitivity used to choose the gains comes either from $H$, used only as a direction, or from a Broyden update learned from measurement. Do not chase the lines Stage 1 flagged; aim at their floor instead.

**How the stages interact.**

- *Stage 1 fixes the drive shape for Stage 2.* Congruence changes only the $N$ drive levels, never the drive coherence or the relative phases. Whatever cross terms Stage 1 chose therefore stay in place for as long as Stage 2 runs. This is why the choice of cross terms in items 2 and 3 matters even under feedback, and why it matters most on a tall plant, where $N$ gains must serve $M$ channels (Section 12).
- *Stage 2 absorbs what Stage 1 cannot know.* FRF error, drift, shaker–structure interaction and nonlinear distortion all show up in the measurement. If they change slowly, the loop converges to the target without modelling them (Section 15). Stage 2 never inverts $H$ and always keeps the drive valid, so it cannot make the drive worse in the way a re-inversion with a poor FRF can (Section 14 found that a naive full-matrix correction degraded suppression to −11 dB).
- *Stage 2 does not feed Stage 1 in normal running.* Stage 1 is re-run only when one of three events makes the drive shape wrong:
    - the FRF is updated by a significant amount (drift, or a new estimate at a higher level);
    - the test level steps up (for example −12, −9, −6, −3 and 0 dB);
    - Stage 2 stalls: the measured error stops falling while it is still outside tolerance at lines that Stage 1 judged reachable. This means the correction needed is a change of drive shape, which $N$ gains cannot make.
- *Re-seeding should carry over what Stage 2 has learned.* A fresh Stage 1 drive starts with the model's errors again. Keep the learned sensitivity (Broyden), or the per-channel trims, and blend the new drive in over a few cycles. Otherwise each re-seed causes a transient.

The current Rattlesnake laws implement the stages separately. `optimal_diagonal`, Pareto and `band_average` are essentially Stage 1 laws: Pareto is open loop, `optimal_diagonal` is open on the response error unless its response trim is enabled, and `band_average` trims only its limit channels. The congruence and Broyden laws are Stage 2 laws whose own startup solve is a plain pseudo-inverse of the specification with a level cap, not the drive of items 2 and 3. The combination described here, with a Stage 1 drive as the congruence startup, has not been implemented or tested.


# 14. How deeply can a mode be suppressed?

**Observation.** From experience across a range of MIMO tests (recalled, not measured from a particular data set), suppressing a structural mode seems to reduce its modal amplitude to roughly 10 % of the unsuppressed value (about −20 dB), and rarely much further. This section treats that figure as a rough rule of thumb to be explained, not as a measured result.

**Mechanism.** To suppress a mode the drives must cancel each other's excitation of it: the modal force $\sum_q \phi_{d,q} X_q$ must be near zero while each term is large. The test below asks which FRF errors break that cancellation.

**Test.** A 3 × 3 colocated modal model with three modes (100, 230 and 410 Hz; ζ = 1, 2 and 3 %), so that modal amplitudes are exact ($\eta = \Phi^{-1} Y$). At the mode-1 resonance (cond($H$) about 2000) the target is the buzz response with mode 1 removed. The drive is computed once from an FRF estimate with errors and applied to the true plant; the residual is the mode-1 amplitude relative to the unsuppressed buzz. Results are medians over 40 random mode-shape sets and 200 error draws each (`suppression_columns.py`); the common-error and frequency-shift rows use one mode-shape set (`suppression.py`).

| FRF error (rms per path or entry) | Residual mode-1 amplitude | Residual (dB) |
|---|---|---|
| Drive-path phase, 1° / 2° / 5° / 10° | 1.3 % / 2.6 % / 6.6 % / 13 % | −38 / −32 / −24 / −18 dB |
| Drive-path gain, 0.25 / 0.5 / 1 / 2 dB | 2.2 % / 4.4 % / 8.7 % / 18 % | −33 / −27 / −21 / −15 dB |
| Independent error on every entry, 5° | 0.7 % | −43 dB |
| Response-channel phase, 5° | 0.03 % | −70 dB |
| Common phase or gain error on all entries | 0 | none |
| Mode-1 resonance shifted 0.02–0.5 Hz (mode shapes unchanged) | 0 | none |

**Drive-path errors set the depth.** An error in drive path $q$ (amplifier, shaker, attachment) multiplies the force actually delivered, so each cancelling term is off by its own error $\varepsilon_q$ and the modal force left over is $\sum_q \varepsilon_q\,\phi_{d,q} X_q$. The residual follows a simple rule,

$$\frac{\text{suppressed}}{\text{unsuppressed}} \approx 0.76 \times \text{rms drive-path error}$$

(phase in radians, gain as a fraction), linear from 1° to 20°. A 10 % residual corresponds to about 7.5° of phase or 1.1 dB of gain error per drive path. The spread is wide: the 90th percentile is about 13 dB worse than the median, presumably for mode-shape geometries where the cancelling forces are large compared with their sum.

**Other errors do much less.** Response-channel errors only relabel what is measured; common errors scale or rotate everything together (the sum rules of Section 3); and an error in the resonance frequency with unchanged mode shapes changes only the gain of mode 1, whose forcing the drive already sets to zero. Independent errors on every FRF entry (estimation noise) limit the residual near the off-resonance background, about −40 dB here. The steep phase slope at a lightly damped resonance is therefore not by itself a reason for the stall in this model; what matters is error that differs between drive paths.

**Physical sources of drive-path error** include amplifier gain drift, shaker–structure interaction at the resonance (force drop-out, which depends on level), back-EMF and current limiting, and attachment stiffness: anything that differs between the low-level FRF measurement and the full-level test. About 1 dB or 7° per path between those two conditions is plausible, which is consistent with the rough −20 dB figure.

**Closed loop.** These results are for a drive computed once from the FRF. With static errors, simple closed-loop corrections in the same model behave differently (`suppression_loop.py`): correcting only the diagonal levels deepens the median residual from −24 dB to −38 dB within about 10 iterations at 5° error, whereas a naive full-matrix correction (with the reference kept positive semidefinite) degrades toward −11 dB, probably because $H \hat G$ is strongly non-normal at the resonance (not investigated further). The Rattlesnake control laws were not simulated. A stall near −20 dB in practice is therefore consistent with drive-path errors that change during the test (level, temperature, shaker heating) faster than the loop corrects them, but this has not been tested.

**Implications.**

- Deeper suppression comes from making the drive paths consistent, not from more drive: measure the FRF near test level, or update it during the test, and watch the drive-point force or current where it is available.
- Response-sensor calibration and a common delay matter little for suppression.
- Going from −20 dB to −40 dB requires drive-path consistency of about 0.75° and 0.1 dB, which is rarely available at a lightly damped resonance.

# 15. High test levels: nonlinear distortion

Everything above assumes a linear plant. At high test levels joints, rattles, friction and shaker–structure interaction add a response component that the FRF does not describe, and experience suggests that at full level the FRF may account for half or less of the control auto-spectra. This section sets out how to keep the diagonal error low in that situation. It follows from the results above and from standard estimation theory, but **it has not been simulated**.

**Model.** At each line

$$S_{yy} = H\,S_{xx}\,H^{H} + S_{nn}$$

where $H$ is the best linear approximation (BLA) of the plant at the current level and drive spectrum, and $S_{nn}$ is the nonlinear distortion. By construction of the BLA, $S_{nn}$ is uncorrelated with the drive at that line, and much of it is generated by drive energy at other frequencies (harmonics, intermodulation, impacts). The fraction of control $i$ that the FRF describes is the multiple coherence

$$\gamma_i^{2} = \frac{\bigl(H S_{xx} H^{H}\bigr)_{ii}}{S_{yy}(i,i)}$$

so "half or less" means $\gamma_i^{2} \le 0.5$. The distortion is not white noise: a local nonlinearity acts as an unmeasured internal force, so its contribution is coherent across the controls, with rank equal to the number of sources. Because it is uncorrelated with the drives, however, no drive at that line can cancel it.

**What a feedback loop does with it.** Suppose the loop corrects the drive from the *measured* diagonals and $S_{nn}$ changes slowly with the drive at that line. The loop then converges, if it converges at all, to

$$\operatorname{diag}\bigl(H S_{xx} H^{H}\bigr) = d - \operatorname{diag}(S_{nn})$$

The distortion is subtracted from the target without ever being modelled, and an FRF error changes the rate of convergence rather than the end point. That a large part of the response is not described by the FRF is therefore not in itself fatal. The difficulties are:

- *Distortion at or above the target* at some channel, $S_{nn}(i,i) \gtrsim d_i$: no drive at that line meets it, and lowering the drive there does not help, because the distortion is fed from other frequencies.
- *A corrected target in an expensive or unreachable place.* Subtracting $S_{nn}$ moves the target point in the pictures of Section 12.1, which show the reachable diagonals at a line and the drive each one costs. The corrected target may land on a steep side, where it is reachable only with a very large drive, or in the grey, outside the set of diagonals any drive can produce.
- *Distortion that grows with the drive,* so the true sensitivity of the measured response to the drive differs from the one $H$ predicts.
- *A noisy, level-dependent $H$.*
- *Cross-term targets the system can no longer produce.* The distortion lowers the coherence between controls.

**Recommendations**, roughly in order of payoff:

1. *Close the loop on the measured diagonals and use $H$ only as a direction.* This is Stage 2 of the Section 13 procedure: the drive is corrected by diagonal congruence, $X \leftarrow D X D$, which rescales the drive levels without changing the drive coherence and so can never produce an invalid drive. The gains come from the measured log error, with a sensitivity computed from $H$ or learned by a Broyden update from measurement; the Broyden form also learns how the distortion changes with drive. Keep the loop gain modest: at low coherence the measured spectra are noisier, and a high gain chases noise.
2. *Estimate $H$ at test level, during the test, with H1.* A low-level system-identification FRF is the wrong linear model at full level. $H_1 = S_{yx} S_{xx}^{-1}$ from the running test data is the BLA for the current level and spectrum, and the distortion acts on it as output noise, which H1 handles correctly; H2 and Hv are biased by it. The random error is larger at low coherence: the normalized error of $|H|$ is about $\sqrt{1-\gamma^{2}} / (|\gamma|\sqrt{2 n_d})$ for $n_d$ averages, about 7 % (0.6 dB, 4°) at $\gamma^{2} = 0.5$ and $n_d = 100$. Section 3, on the sensitivity of the drive to FRF errors, found that at cond($H$) = 99 a 1° phase error in one FRF entry changes a drive PSD by about 3 dB, so 4° is large at ill-conditioned lines. Section 14, on mode suppression, found the residual modal amplitude to be about 0.76 times the rms drive-path error, so 4° limits suppression to about −26 dB. Use more averages than usual and update $H$ slowly.
3. *Specify the diagonals only*, leaving the cross terms free or deriving them from the drive. Section 12 showed that with more controls than drives the target cross terms change the achieved diagonals, and that optimizing the drive directly on the diagonal error beats any fixed choice of cross terms; Section 13 found that prescribed cross terms cost accuracy once the drive limit binds. Buzz coherence measured at low level, or nearly independent drive coherence from a low-level FRF, is coherence the system cannot produce at full level; insisting on it spends drive and can increase the diagonal error.
4. *Bound the drive and prefer under-driving.* FRF errors are amplified by cond($H$) when the drive is computed through the inverse (Section 3, above). Use a firmer pseudo-inverse cutoff, or the drive-limited fit of Section 8, which minimizes the relative diagonal error subject to a cap on drive power and met the target exactly on 83 % of lines with a cap of 10 times the buzz drive. Fit with the linear relative residual: Section 13, point 5, shows it under-drives a channel rather than over-testing when the cap binds (over-tests of at most about 1 dB, against up to 7 dB with a dB residual). For a nonlinear article this matters twice over, because over-driving creates more distortion.
5. *Step up the level and re-identify at each step* (for example −12, −9, −6, −3 and 0 dB), updating H1 at each step and starting from the previous step's converged drive scaled up, not from a fresh inverse. This also shows how the distortion grows with level, and where it will stand at full level.
6. *Identify the lines that cannot be met and stop chasing them.* $(1 - \gamma_i^{2})\,S_{yy}(i,i)$ estimates the distortion floor. Where it approaches the target, freeze the drive at that line and report the floor, instead of letting an integrating loop wind its drive down to zero or into its limit.
7. *Look beyond per-line control.* Because the distortion at one line comes from energy at others, the effective levers are global: reducing the drive in the band that excites a rattle (often a resonance), changing shaker placement or attachment, or relaxing the tolerance at distortion-dominated lines. The coherence data of item 6 shows where.

**Testing these recommendations.** The 3 × 3 model could test them in two ways. A spectral surrogate, with $S_{nn}$ growing with drive level and spread across frequency, would compare model-based drives, closed loops with a low-level FRF and with a test-level H1, and diagonal congruence. A time-domain random simulation with a real nonlinear element (a cubic spring or a gap) would produce real distortion and a real level-dependent BLA.
