# 물리 시뮬레이션 엔진 핵심 수식·재료 계수 명세서 (★★★ 우선순위 중심)

이 문서는 요청하신 층별 계산 목록(A~J) 중 **첫 충돌 시연 및 핵심 솔버 구축에 즉시 필요한 ★★★ 우선순위 항목**을 중심으로 수식, 변수 정의, SI 단위, 유효 범위, 검증된 문헌 출처를 정리한 기술 명세서입니다. 재료 교체가 쉽도록 **재료 계수표는 별도 섹션으로 분리**했으며, 마지막에 **4단계 구현 마일스톤 로드맵**을 포함했습니다.

> **단위계 및 구현 원칙**: 모든 수식은 국제단위계(**SI**: $\text{m, kg, s, K, Pa, J, N, rad}$)로 통일합니다. 내부 계산은 **FP64**를 기본으로 하며, 입자 수가 많은 GPU 경로에서만 무차원화한 FP32를 선택적으로 사용합니다. 재료 계수는 **EOS · 강도 · 파괴** 3개 블록으로 분리해 외부 JSON에서 로드합니다.

---

## A. 기반 (★★★)

### A.1 시간 적분 및 적응형 타임스텝 (CFL 조건)

| 기법 | 갱신 수식 | 정확도 / 특성 | 유효 범위 및 주의사항 |
| :--- | :--- | :--- | :--- |
| **심플렉틱 오일러 (Semi-implicit Euler)** | $\mathbf{v}_{n+1} = \mathbf{v}_n + \mathbf{a}(\mathbf{x}_n)\,\Delta t$<br>$\mathbf{x}_{n+1} = \mathbf{x}_n + \mathbf{v}_{n+1}\,\Delta t$ | 1차 정확도, 심플렉틱(에너지 유계 보존) | 강체·게임 물리 기본 적분기. 진동계에서 명시적 오일러와 달리 에너지가 발산하지 않음 |
| **속도 베를레 (Velocity Verlet)** | $\mathbf{x}_{n+1} = \mathbf{x}_n + \mathbf{v}_n \Delta t + \tfrac{1}{2}\mathbf{a}_n \Delta t^2$<br>$\mathbf{v}_{n+1} = \mathbf{v}_n + \tfrac{1}{2}(\mathbf{a}_n + \mathbf{a}_{n+1})\Delta t$ | 2차 정확도, 시간 가역·심플렉틱 | SPH·분자동역학·연속체 솔버의 표준 적분기. 힘 계산이 스텝당 1회로 효율적 |
| **4차 Runge-Kutta (RK4)** | $k_1 = f(t_n, y_n)$<br>$k_2 = f(t_n+\tfrac{\Delta t}{2}, y_n+\tfrac{\Delta t}{2}k_1)$<br>$k_3 = f(t_n+\tfrac{\Delta t}{2}, y_n+\tfrac{\Delta t}{2}k_2)$<br>$k_4 = f(t_n+\Delta t, y_n+\Delta t k_3)$<br>$y_{n+1} = y_n + \tfrac{\Delta t}{6}(k_1+2k_2+2k_3+k_4)$ | 4차 정확도, 비심플렉틱 | 탄도 궤적(F), Alekseevskii–Tate 관통 ODE(G) 등 고정밀 상미분방정식에 적합. 대규모 입자계에서는 메모리·연산 비용 4배 |

**적응형 타임스텝 (CFL 조건)**:
$$\Delta t = C_{\text{CFL}} \min_i \left( \frac{h_i}{c_i + \|\mathbf{v}_i\|}, \; \sqrt{\frac{h_i}{\|\mathbf{a}_i\|}} \right)$$

- $h_i$: 입자 $i$의 스무딩 길이 또는 요소 특성 길이 ($\text{m}$)
- $c_i$: 국소 음속 ($\text{m/s}$), $\mathbf{v}_i$: 속도 ($\text{m/s}$), $\mathbf{a}_i$: 가속도 ($\text{m/s}^2$)
- $C_{\text{CFL}}$: 안전 계수 (무차원, 통상 $0.2 \sim 0.4$; 충격파·인공점성 포함 시 $\le 0.25$ 권장)
- **출처**: [Monaghan (1992) SPH Review / Tellurion Implementation](https://tellurion.dev/playgrounds/bsc-y3s1/AST3014-sph-sod-shock-tube/index.html), [AUTODYN Theory Manual](https://www.researchgate.net/profile/Alireza_Rashiddel/post/Is_there_a_way_to_implement_a_large_strain_viscoelastic_material_model_in_AUTODYN/attachment/5f85890de66b860001a8503c/AS%3A946132159045637%401602586893515/download/0-theory_manual_AUTODYN.pdf)

---

### A.2 단위계와 무차원화 규칙

내부 솔버는 모든 물리량을 SI(FP64)로 유지하되, 고속 충격·폭발 영역($\Delta t \sim 10^{-8}\,\text{s}$, $P \sim 10^{10}\,\text{Pa}$)에서 GPU FP32 경로 사용 시 언더플로우/오버플로우를 방지하기 위해 **특성 스케일 $(L_0, M_0, T_0)$ 기반 무차원화**를 적용합니다.

$$x^* = \frac{x}{L_0}, \quad t^* = \frac{t}{T_0}, \quad \rho^* = \frac{\rho}{M_0 / L_0^3}, \quad v^* = \frac{v}{L_0 / T_0}, \quad P^* = \frac{P}{M_0 / (L_0 T_0^2)}$$

| 자주 쓰이는 문헌 단위 | SI 변환식 | 비고 |
| :--- | :--- | :--- |
| 밀도 $\text{g/cm}^3$ | $\times 10^3 \rightarrow \text{kg/m}^3$ | 금속·폭약 문헌 다수 |
| 응력·압력 $\text{MPa}$ / $\text{GPa}$ / $\text{Mbar}$ | $\times 10^6$ / $\times 10^9$ / $\times 10^{11} \rightarrow \text{Pa}$ | [MatProps OSTI](https://www.osti.gov/servlets/purl/924956) |
| 음속 $\text{cm}/\mu\text{s}$ | $\times 10^4 \rightarrow \text{m/s}$ | 충격파 Hugoniot 문헌 |

---

### A.3 좌표계와 쿼터니언 회전 (2D/3D 공통)

- **좌표계 규약**: 오른손 직교 좌표계(3D: $+X$ 우측, $+Y$ 상향, $+Z$ 화면 밖; 2D는 $XY$ 평면, 회전축 $+Z$).
- **단위 쿼터니언**: $\mathbf{q} = (w, x, y, z) = \left(\cos\tfrac{\theta}{2}, \; \hat{\mathbf{n}}\sin\tfrac{\theta}{2}\right)$, $\|\mathbf{q}\| = 1$.
- **벡터 회전**: $\mathbf{v}' = \mathbf{q} \otimes (0, \mathbf{v}) \otimes \mathbf{q}^*$ (여기서 $\mathbf{q}^* = (w, -x, -y, -z)$).
- **각속도 적분**:
$$\dot{\mathbf{q}} = \frac{1}{2}\,(0, \boldsymbol{\omega}) \otimes \mathbf{q}, \qquad \mathbf{q}_{n+1} = \frac{\mathbf{q}_n + \dot{\mathbf{q}}_n \Delta t}{\|\mathbf{q}_n + \dot{\mathbf{q}}_n \Delta t\|}$$
- **주의사항**: 수치 오차 누적을 막기 위해 매 스텝 정규화($\mathbf{q} \leftarrow \mathbf{q}/\|\mathbf{q}\|$) 필수.

---

## B. 강체·구조물 (★★★)

### B.1 강체 동역학 및 충돌 충격량

**월드 공간 관성 텐서 및 오일러 회전 방정식**:
$$\mathbf{I}_w = \mathbf{R}\mathbf{I}_{\text{local}}\mathbf{R}^T, \qquad \mathbf{I}_w \dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}_w \boldsymbol{\omega}) = \boldsymbol{\tau}$$

**두 강체 $A, B$의 충돌 법선 충격량 ($j_n$)**:
접촉점 상대 속도 $\mathbf{v}_{\text{rel}} = (\mathbf{v}_B + \boldsymbol{\omega}_B \times \mathbf{r}_B) - (\mathbf{v}_A + \boldsymbol{\omega}_A \times \mathbf{r}_A)$, 법선 단위벡터 $\hat{\mathbf{n}}$ ($A \to B$)에 대해:
$$j_n = \frac{-(1 + e)\,(\mathbf{v}_{\text{rel}} \cdot \hat{\mathbf{n}})}{m_A^{-1} + m_B^{-1} + \hat{\mathbf{n}} \cdot \left[\mathbf{I}_A^{-1}(\mathbf{r}_A \times \hat{\mathbf{n}}) \times \mathbf{r}_A + \mathbf{I}_B^{-1}(\mathbf{r}_B \times \hat{\mathbf{n}}) \times \mathbf{r}_B\right]}$$

**쿨롱 마찰 접선 충격량 ($j_t$)**:
접선 방향 단위벡터 $\hat{\mathbf{t}} = \text{normalize}(\mathbf{v}_{\text{rel}} - (\mathbf{v}_{\text{rel}}\cdot\hat{\mathbf{n}})\hat{\mathbf{n}})$에 대해 비제약 접선 충격량 $j_t^*$를 계산한 뒤 마찰 원뿔로 클램핑:
$$|j_t| \le \mu_s j_n \quad (\text{정지}), \qquad j_t = \text{clamp}(j_t^*, \; -\mu_k j_n, \; \mu_k j_n) \quad (\text{운동})$$

- $m_A, m_B$: 질량 ($\text{kg}$), $\mathbf{I}_A, \mathbf{I}_B$: 월드 관성 텐서 ($\text{kg}\cdot\text{m}^2$)
- $\mathbf{r}_A, \mathbf{r}_B$: 질량 중심에서 접촉점까지의 벡터 ($\text{m}$)
- $e \in [0, 1]$: 반발계수 (무차원), $\mu_s, \mu_k$: 정지/운동 마찰계수 (무차원)
- **유효 범위**: 강체 가정이 성립하는 저속 충돌(변형 에너지가 전체 운동에너지 대비 무시 가능할 때). 고속 충돌은 C/D 연속체 모드로 전환.

---

### B.2 구속조건 솔버 (XPBD)

기존 PBD의 타임스텝·반복 횟수 의존성 문제를 해결한 **XPBD (Extended Position-Based Dynamics)** 수식입니다. 관절, 힌지, 로프, 소프트바디까지 단일 프레임워크로 통합할 수 있습니다.

**라그랑주 승수 증분 ($\Delta \lambda$) 및 위치 보정 ($\Delta \mathbf{x}_i$)**:
$$\Delta \lambda = \frac{-C(\mathbf{x}) - \tilde{\alpha}\,\lambda}{\sum_i w_i \|\nabla_{\mathbf{x}_i} C(\mathbf{x})\|^2 + \tilde{\alpha}}, \qquad \tilde{\alpha} = \frac{\alpha}{\Delta t^2}$$
$$\Delta \mathbf{x}_i = w_i\,\Delta \lambda\,\nabla_{\mathbf{x}_i} C(\mathbf{x}), \qquad \lambda \leftarrow \lambda + \Delta \lambda$$

- $C(\mathbf{x})$: 스칼라 구속조건 함수 (예: 거리 구속 $C = \|\mathbf{x}_1 - \mathbf{x}_2\| - L_0$, 단위 $\text{m}$)
- $w_i = m_i^{-1}$: 역질량 ($\text{kg}^{-1}$; 고정체는 $0$)
- $\alpha = k^{-1}$: 컴플라이언스(강성의 역수, 거리 구속 기준 $\text{m/N}$). $\alpha = 0$이면 완전 강체 구속.
- **출처**: [Macklin, Müller, Chentanez (2016), *XPBD: Position-Based Simulation of Compliant Constrained Dynamics*](https://matthias-research.github.io/pages/publications/XPBD.pdf)

---

## C. 연속체 역학 (★★★)

### C.1 보존 법칙 (라그랑주 형식)

| 보존 법칙 | 지배 방정식 | 변수 및 SI 단위 |
| :--- | :--- | :--- |
| **질량 보존** | $\dfrac{D\rho}{Dt} = -\rho\,\nabla\cdot\mathbf{v}$ | $\rho$: 밀도 ($\text{kg/m}^3$), $\mathbf{v}$: 속도 ($\text{m/s}$) |
| **운동량 보존** | $\rho\dfrac{D\mathbf{v}}{Dt} = \nabla\cdot\boldsymbol{\sigma} + \rho\mathbf{b}$ | $\boldsymbol{\sigma}$: 코시 응력 텐서 ($\text{Pa}$), $\mathbf{b}$: 체적력 ($\text{m/s}^2$) |
| **내부에너지 보존** | $\rho\dfrac{De}{Dt} = \boldsymbol{\sigma} : \mathbf{D} - \nabla\cdot\mathbf{q} + \rho \dot{r}$ | $e$: 비내부에너지 ($\text{J/kg}$), $\mathbf{D}$: 변형률 속도 텐서 ($\text{s}^{-1}$), $\mathbf{q}$: 열유속 ($\text{W/m}^2$) |

- **출처**: [AUTODYN Theory Manual](https://www.researchgate.net/profile/Alireza_Rashiddel/post/Is_there_a_way_to_implement_a_large_strain_viscoelastic_material_model_in_AUTODYN/attachment/5f85890de66b860001a8503c/AS%3A946132159045637%401602586893515/download/0-theory_manual_AUTODYN.pdf)

---

### C.2 변형률·응력 텐서 및 대변형 객관적 응력 속도

**응력 텐서 분해** (압축 압력 $p > 0$ 규약):
$$\boldsymbol{\sigma} = -p\mathbf{I} + \mathbf{s}, \qquad p = -\frac{1}{3}\operatorname{tr}(\boldsymbol{\sigma})$$

**속도 구배 분해** ($\mathbf{L} = \nabla\mathbf{v}$):
$$\mathbf{D} = \frac{1}{2}(\mathbf{L} + \mathbf{L}^T) \quad (\text{변형률 속도}), \qquad \mathbf{W} = \frac{1}{2}(\mathbf{L} - \mathbf{L}^T) \quad (\text{스핀 텐서})$$

**Jaumann 객관적 응력 속도 (대변형 강체 회전 보정)**:
$$\overset{\nabla}{\mathbf{s}} = \frac{D\mathbf{s}}{Dt} - \mathbf{W}\mathbf{s} + \mathbf{s}\mathbf{W} = 2G\left(\mathbf{D} - \frac{1}{3}\operatorname{tr}(\mathbf{D})\mathbf{I}\right)$$

- $\mathbf{s}$: 편차 응력 텐서 ($\text{Pa}$), $G$: 전단 탄성계수 ($\text{Pa}$; 별도 부록 1의 각 재료표 참조).
- **유효 범위**: 소성 대변형 및 고속 충돌 해석의 표준. 단순 전단 변형률이 매우 클 때($\gamma > 2$) 미세한 응력 진동이 발생할 수 있으나, 대부분의 고속 충돌 코드(AUTODYN, LS-DYNA, SPH)에서 기본 채택.

---

### C.3 상태방정식 (EOS)

#### 1) 고체(금속)용: Mie–Grüneisen EOS (선형 충격파 Hugoniot 형식)
압축률 $\mu = \frac{\rho}{\rho_0} - 1$에 대해, 압축 상태($\mu > 0$):
$$p(\rho, e) = \frac{\rho_0 c_0^2 \mu \left[1 + \left(1 - \frac{\Gamma_0}{2}\right)\mu - \frac{a}{2}\mu^2\right]}{\left[1 - (s - 1)\mu\right]^2} + (\Gamma_0 + a\mu)\rho_0 e$$
팽창 상태($\mu < 0$):
$$p(\rho, e) = \rho_0 c_0^2 \mu + (\Gamma_0 + a\mu)\rho_0 e$$

- $c_0$: 체적 음속 ($\text{m/s}$), $s$: $U_s = c_0 + s U_p$ 선형 Hugoniot 기울기 (무차원)
- $\Gamma_0$: Grüneisen 계수 (무차원), $a$: 1차 부피 보정 계수 (무차원, 생략 시 $a=0$)
- **유효 범위**: 고압 충격파 압축 영역($\mu < \frac{1}{s-1}$). 초고속 충돌($> 7\text{ km/s}$) 기화·플라즈마 영역은 본 범위 밖(추후 필요 시 Tillotson EOS 확장).
- **출처**: [ASME J. Fluids Eng. (2015)](https://asmedigitalcollection.asme.org/fluidsengineering/article/137/4/041101/371930/On-the-Fluidic-Response-of-Structures-in), [MatProps OSTI](https://www.osti.gov/servlets/purl/924956)

#### 2) 기체용: 이상기체 EOS
$$p = (\gamma - 1)\rho e$$
- $\gamma = c_p / c_v$: 비열비 (공기 기준 $1.4$), $e = c_v T$: 비내부에너지 ($\text{J/kg}$).
- **출처**: [ASCE Library JPSEA2](https://ascelibrary.com/doi/10.1061/JPSEA2.PSENG-2349)

#### 3) 폭약 생성물용: JWL (Jones–Wilkins–Lee) EOS
상대 부피 $V = \rho_0 / \rho$에 대해:
$$p(V, E) = A\left(1 - \frac{\omega}{R_1 V}\right)e^{-R_1 V} + B\left(1 - \frac{\omega}{R_2 V}\right)e^{-R_2 V} + \frac{\omega E}{V}$$
- $A, B$: 압력 상수 ($\text{Pa}$), $R_1, R_2, \omega$: 무차원 상수, $E = \rho_0 e$: 초기 단위체적당 내부에너지 ($\text{J/m}^3$)
- **유효 범위**: 고폭약 폭굉 생성물의 고압 팽창($V \approx 1 \sim 10$). 대팽창($V \gg 10$) 시 이상기체 극한 $p \to \omega E / V$로 자연 수렴.
- **출처**: [ASCE Library JPSEA2](https://ascelibrary.com/doi/10.1061/JPSEA2.PSENG-2349), [HAL 05585570](https://hal.science/hal-05585570/document)

#### 4) 콘크리트용: HJC 3구간 정수압 EOS
체적 변형률 $\mu = \frac{\rho}{\rho_0} - 1$에 대해 하중(Loading) 경로를 3개 구간으로 구분합니다.

| 구간 | 조건 | 하중(Loading) 압력 수식 | 물리적 의미 |
| :--- | :--- | :--- | :--- |
| **1. 선형 탄성** | $p \le p_{\text{crush}}$ ($\mu \le \mu_{\text{crush}}$) | $p = K\mu, \quad K = \dfrac{p_{\text{crush}}}{\mu_{\text{crush}}}$ | 공극 붕괴 전 탄성 압축·인장 ($p \ge -T(1-D)$) |
| **2. 전이 (압궤)** | $p_{\text{crush}} < p < p_{\text{lock}}$ | $p = p_{\text{crush}} + \dfrac{p_{\text{lock}} - p_{\text{crush}}}{\mu_{\text{lock}} - \mu_{\text{crush}}}(\mu - \mu_{\text{crush}})$ | 내부 공극이 소성 붕괴되며 압궤 진행 |
| **3. 완전 치밀화** | $p \ge p_{\text{lock}}$ ($\mu \ge \mu_{\text{lock}}$) | $p = K_1\bar{\mu} + K_2\bar{\mu}^2 + K_3\bar{\mu}^3, \quad \bar{\mu} = \dfrac{\mu - \mu_{\text{lock}}}{1 + \mu_{\text{lock}}}$ | 공극이 완전히 닫힌 고체 골재의 비선형 압축 |

- **제하(Unloading)**: 1구간은 탄성 기울기 $K$로 복귀하며, 2구간 이후 제하 시에는 도달한 최대 체적변형률 $\mu_{\max}$에 따라 탄성 체적계수 $K$와 완전 치밀화 체적계수 $K_1$ 사이를 선형 보간한 기울기 $K_u = (1 - F)K + F K_1$ ($F = \frac{\mu_{\max} - \mu_{\text{crush}}}{\mu_{\text{lock}} - \mu_{\text{crush}}} \in [0, 1]$)로 제하합니다.
- **출처**: [LS-DYNA Theory Manual MAT 111](https://lsdyna.ansys.com/wp-content/themes/lsdyna/dynamat/pdfs/mat_111_theory.pdf), [Extrica (2026)](https://www.extrica.com/article/26062), [Altair Radioss MAT/LAW126](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/mat_law126_johnson_holmquist_concrete_starter_r.htm)

---

### C.4 강도(소성) 모델

#### 1) 금속용: Johnson–Cook 유동응력 모델 + von Mises 항복
등가 von Mises 응력 $\sigma_{\text{eq}} = \sqrt{\tfrac{3}{2}\mathbf{s}:\mathbf{s}}$가 유동응력 $\sigma_y$를 초과하면 방사 복귀(Radial Return)로 $\mathbf{s}$를 항복면 위로 투영합니다.
$$\sigma_y = \left[A + B(\varepsilon_p)^n\right]\left[1 + C\ln\dot{\varepsilon}^*\right]\left[1 - (T^*)^m\right]$$
$$\dot{\varepsilon}^* = \frac{\dot{\varepsilon}_p}{\dot{\varepsilon}_0}, \qquad T^* = \frac{T - T_r}{T_m - T_r} \in [0, 1]$$

- $A$: 기준 항복강도 ($\text{Pa}$), $B$: 변형률 경화 계수 ($\text{Pa}$), $n$: 경화 지수 (무차원)
- $C$: 변형률 속도 민감도 (무차원), $m$: 열연화 지수 (무차원)
- 단열 온도 상승: $\Delta T = \dfrac{\beta}{\rho c_p}\int \sigma_{\text{eq}}\,d\varepsilon_p$ (Taylor–Quinney 계수 $\beta \approx 0.9$)
- **유효 범위**: 금속 대변형·고변형률 속도($\dot{\varepsilon}_p \sim 10^0 \text{–} 10^5\,\text{s}^{-1}$). $\dot{\varepsilon}^* < 1$이면 $\ln\dot{\varepsilon}^* = 0$으로 클램핑.
- **출처**: [OSTI 15005327](https://www.osti.gov/servlets/purl/15005327), [ASCE Library](https://ascelibrary.org/doi/10.1061/%28ASCE%29EM.1943-7889.0000264), [Mathech](https://mathech.com/abaqus/johnson-cook-damage-model-in-abaqus-theory-and-implementation/)

#### 2) 콘크리트용: Holmquist–Johnson–Cook (HJC) 강도 모델
무차원 등가응력 $\sigma^* = \sigma_{\text{eq}} / f'_c$, 무차원 압력 $p^* = p / f'_c$에 대해:
$$\sigma^* = \left[A(1 - D) + B(p^*)^N\right]\left[1 + C\ln\dot{\varepsilon}^*\right] \le S_{\max}$$
- $f'_c$: 일축 압축강도 ($\text{Pa}$), $D \in [0, 1]$: 손상 변수, $A, B, N, C, S_{\max}$: 무차원 재료 상수.
- **출처**: [LS-DYNA Theory Manual MAT 111](https://lsdyna.ansys.com/wp-content/themes/lsdyna/dynamat/pdfs/mat_111_theory.pdf), [Altair Radioss MAT/LAW126](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/mat_law126_johnson_holmquist_concrete_starter_r.htm), [WIT Press SU04](https://www.witpress.com/Secure/elibrary/papers/SU04/SU04016FU.pdf)

---

### C.5 파괴·손상 모델 (연성 파괴, HJC 손상, 스폴, 침식)

**1) 금속용: Johnson–Cook 누적 연성 파괴**:
$$D = \sum \frac{\Delta \varepsilon_p}{\varepsilon_f}, \qquad \varepsilon_f = \left[D_1 + D_2 \exp\left(D_3 \sigma^*\right)\right]\left[1 + D_4 \ln\dot{\varepsilon}^*\right]\left[1 + D_5 T^*\right]$$
- $\sigma^* = \frac{\sigma_m}{\sigma_{\text{eq}}} = -\frac{p}{\sigma_{\text{eq}}}$: 응력 삼축성(stress triaxiality, 인장 양수 규약). *주의: 일부 문헌은 $p/\sigma_{\text{eq}}$(압축 양수)를 쓰므로 $D_3$의 부호 규약을 반드시 계수표와 일치시켜야 합니다.*
- $D \ge 1$ 도달 시 재료 파손 판정 (편차 응력 $\mathbf{s} \to \mathbf{0}$, 인장 압력 $p < 0$ 차단).
- **출처**: [OSTI 15005327](https://www.osti.gov/servlets/purl/15005327), [Mathech](https://mathech.com/abaqus/johnson-cook-damage-model-in-abaqus-theory-and-implementation/)

**2) 콘크리트용: HJC 누적 손상 모델**:
등가 소성 변형률 증분 $\Delta \varepsilon_p$와 소성 체적 변형률 증분 $\Delta \mu_p$를 함께 누적합니다.
$$D = \sum \frac{\Delta \varepsilon_p + \Delta \mu_p}{\varepsilon_p^f + \mu_p^f}, \qquad \varepsilon_p^f + \mu_p^f = D_1(p^* + T^*)^{D_2} \ge \varepsilon_{f,\min}$$
- $T^* = T / f'_c$: 무차원 최대 인장 정수압 강도, $\varepsilon_{f,\min}$(`EFMIN`): 파손 최소 변형률 하한(무차원).
- $p^* + T^* \le 0$이면 즉시 인장 파단 처리.
- **출처**: [LS-DYNA Theory Manual MAT 111](https://lsdyna.ansys.com/wp-content/themes/lsdyna/dynamat/pdfs/mat_111_theory.pdf), [Extrica (2026)](https://www.extrica.com/article/26062)

**3) 스폴 (Spall) 파손 판정**:
$$p < -p_{\text{spall}} \quad (\text{또는 } \sigma_{\max} > \sigma_{\text{spall}}) \implies \text{인장 파단 발생}$$
- 파단 후 해당 입자/요소는 인장력을 지지하지 못함($p \leftarrow \max(p, 0)$, $\mathbf{s} \leftarrow \mathbf{0}$).

**4) 침식 (Erosion) 처리**:
- FEM에서는 극심한 요소 왜곡($\varepsilon_{\text{eff}} > \varepsilon_{\text{erode}}$, 통상 $1.5 \sim 2.0$)으로 타임스텝이 붕괴할 때 요소를 삭제하되, 질량·운동량 보존을 위해 절점 질량은 유지할 수 있습니다. SPH는 무격자이므로 별도 요소 삭제 없이 $D \ge 1$인 입자의 인장·전단 응력만 제거하면 자연스럽게 파단·분리가 표현됩니다.

---

## D. 이산화 방법 — SPH (★★★)

### D.1 커널 함수 (Cubic Spline & Wendland C2)

무차원 거리 $q = \|\mathbf{x}_i - \mathbf{x}_j\| / h$에 대해:

**Cubic Spline (M4, 지지 반경 $2h$)**:
$$W(q, h) = \alpha_d \begin{cases} 1 - \frac{3}{2}q^2 + \frac{3}{4}q^3 & 0 \le q < 1 \\ \frac{1}{4}(2 - q)^3 & 1 \le q < 2 \\ 0 & q \ge 2 \end{cases}$$
- 정규화 상수 $\alpha_d$: 1D $\frac{2}{3h}$, 2D $\frac{10}{7\pi h^2}$, 3D $\frac{1}{\pi h^3}$.

**Wendland C2 (3D 기준, 지지 반경 $2h$, 페어링 불안정 억제에 유리)**:
$$W(q, h) = \frac{21}{16\pi h^3}\left(1 - \frac{q}{2}\right)^4 (2q + 1), \qquad 0 \le q < 2$$

- **출처**: [Tellurion SPH Sod](https://tellurion.dev/playgrounds/bsc-y3s1/AST3014-sph-sod-shock-tube/index.html), [LIGGGHTS SPH Documentation](https://www.cfdem.com/media/DEM/docu/pair_sph_artvisc_tenscorr.html)

---

### D.2 밀도·운동량·에너지 갱신 및 인공 점성

**연속 방정식 (밀도 갱신)**:
$$\frac{D\rho_i}{Dt} = \sum_j m_j (\mathbf{v}_i - \mathbf{v}_j) \cdot \nabla_i W_{ij}$$

**운동량 방정식 (고체 응력 + Monaghan 인공 점성 + 인장 불안정 보정)**:
$$\frac{D\mathbf{v}_i}{Dt} = \sum_j m_j \left( \frac{\boldsymbol{\sigma}_i}{\rho_i^2} + \frac{\boldsymbol{\sigma}_j}{\rho_j^2} - \Pi_{ij}\mathbf{I} + \mathbf{R}_{ij} f_{ij}^n \right) \nabla_i W_{ij}$$

**Monaghan 인공 점성 ($\Pi_{ij}$)** ($\mathbf{v}_{ij}\cdot\mathbf{x}_{ij} < 0$인 접근 시에만 활성):
$$\Pi_{ij} = \frac{-\alpha_{\Pi}\bar{c}_{ij}\phi_{ij} + \beta_{\Pi}\phi_{ij}^2}{\bar{\rho}_{ij}}, \qquad \phi_{ij} = \frac{h_{ij}(\mathbf{v}_{ij}\cdot\mathbf{x}_{ij})}{\|\mathbf{x}_{ij}\|^2 + 0.01 h_{ij}^2}$$
- 기본 계수: $\alpha_{\Pi} = 1.0$, $\beta_{\Pi} = 2.0$ ([Tellurion](https://tellurion.dev/playgrounds/bsc-y3s1/AST3014-sph-sod-shock-tube/index.html)).

**인장 불안정 보정 (Monaghan 2000 인공 응력 $\mathbf{R}_{ij} f_{ij}^n$)**:
$$f_{ij} = \frac{W(r_{ij}, h)}{W(\Delta p, h)}, \qquad R_{ij} = R_i + R_j$$
- 주응력 $\sigma_{aa} > 0$(인장)일 때 $R_{aa,i} = -\epsilon_{\text{tens}} \frac{\sigma_{aa,i}}{\rho_i^2}$ ($\epsilon_{\text{tens}} \approx 0.2 \sim 0.3$, $n = 4$, $\Delta p$는 초기 입자 간격). 고체 인장 시 입자 뭉침(clumping) 방지 ([LIGGGHTS](https://www.cfdem.com/media/DEM/docu/pair_sph_artvisc_tenscorr.html)).

**경계 처리**: 강체 벽면은 2~3층의 가상(Ghost/Dummy) 입자로 배치하고 법선 속도를 반전시켜 침투를 방지합니다.

---

## E. 폭발·충격파 (★★★)

### E.1 폭약 반응 (프로그램 연소 모델)

폭굉파가 점화점 $\mathbf{x}_0$에서 일정한 Chapman–Jouguet(CJ) 폭굉 속도 $D_{CJ}$로 전파할 때, 각 입자/요소의 도착 시간 $t_b = \|\mathbf{x} - \mathbf{x}_0\| / D_{CJ}$을 기준으로 **반응 진행도(Burn Fraction) $F \in [0, 1]$**를 정의합니다.

$$F = \min\!\left(1, \; \max\!\left(\frac{t - t_b}{n_b \Delta t_{\text{burn}}}, \; \frac{1 - V}{1 - V_{CJ}}\right)\right), \qquad \Delta t_{\text{burn}} = \frac{\Delta x}{D_{CJ}}$$
- 실제 압력: $p = F \cdot p_{\text{JWL}}(V, E)$ (여기서 $n_b \approx 2 \sim 3$은 충격파면을 몇 개의 격자/입자에 걸쳐 부드럽게 퍼뜨릴지 결정).
- **유효 범위**: 이상 고폭약의 1차 모델링(LS-DYNA / AUTODYN 표준 Programmed Burn).

### E.2 폭발 생성물 팽창 및 압력 이력
- $F = 1$ 도달 후 C.3의 **JWL EOS**로 압력 $p(V, E)$를 갱신합니다.
- 에너지 방출은 초기 비내부에너지 $E_0$가 팽창 일($-p\,dV$)을 통해 주변 매질(공기·금속 케이스)의 운동에너지로 전환되는 과정으로 자동 반영됩니다.
- **출처**: [HAL 05585570](https://hal.science/hal-05585570/document), [ASCE Library JPSEA2](https://ascelibrary.com/doi/10.1061/JPSEA2.PSENG-2349)

---

## F. 파편 (★★★)

### F.1 파편 초기 속도 (Gurney 방정식)

폭약 질량 $C$ ($\text{kg}$), 비행판/외피 질량 $M$ ($\text{kg}$), 반대편 탬퍼(배면판) 질량 $N$ ($\text{kg}$), 폭약 특성 Gurney 속도 $\sqrt{2E}$ ($\text{m/s}$)에 대해:

| 형상 | 초기 속도 $V_0$ 또는 $V_M$ ($\text{m/s}$) | 적용 예 및 비고 |
| :--- | :--- | :--- |
| **원통형 (Cylindrical)** | $V_0 = \sqrt{2E}\left(\dfrac{M}{C} + \dfrac{1}{2}\right)^{-1/2}$ | 포탄·탄두 외피 |
| **구형 (Spherical)** | $V_0 = \sqrt{2E}\left(\dfrac{M}{C} + \dfrac{3}{5}\right)^{-1/2}$ | 수류탄·구형 자탄 |
| **대칭 샌드위치 (Symmetrical Sandwich)** | $V_0 = \sqrt{2E}\left(\dfrac{2M}{C} + \dfrac{1}{3}\right)^{-1/2}$ | 양면 동일 질량 $M$ 판 (세제곱 항 없음) |
| **비대칭 샌드위치 (Asymmetrical Sandwich)** | $V_M = \sqrt{2E}\left[\dfrac{1 + A^3}{3(1 + A)} + \dfrac{N}{C}A^2 + \dfrac{M}{C}\right]^{-1/2}$, $\;A = \dfrac{1 + 2M/C}{1 + 2N/C}$ | 양면 질량 $M \neq N$ (세제곱 항 포함; $M=N$이면 $A=1$이 되어 대칭 식과 일치) |
| **개방면 샌드위치 (Open-Face, $N=0$)** | $V_0 = \sqrt{2E}\left[\dfrac{1 + (1 + 2M/C)^3}{6(1 + M/C)} + \dfrac{M}{C}\right]^{-1/2}$ | 한쪽 면만 판이 붙은 구조 (비대칭 식의 $N=0$ 특수해) |

- **유효 범위**: 균일 두께 외피, $0.1 \lesssim M/C \lesssim 10$.
- **출처**: [Wikipedia: Gurney equations](https://en.wikipedia.org/wiki/Gurney_equations), [UN SaferGuard IATG 01.80](https://unsaferguard.org/un-saferguard/gurney)

### F.2 파편 질량 분포 (Mott 분포)

질량 $m$ 이상인 파편의 누적 개수 $N(m)$:
$$N(m) = N_0 \exp\!\left(-\sqrt{\frac{m}{\mu}}\right), \qquad \bar{m} = 2\mu = \frac{M_0}{N_0}$$
확률밀도함수(샘플링용):
$$f(m) = \frac{1}{2\mu}\left(\frac{m}{\mu}\right)^{-1/2}\exp\!\left(-\sqrt{\frac{m}{\mu}}\right)$$
- $M_0$: 전체 외피 질량 ($\text{kg}$), $\mu$: 특성 질량 ($\text{kg}$, 평균 파편 질량의 절반), $N_0$: 총 파편 수.
- **출처**: [ResearchGate: Mott's Distribution (2023)](https://www.researchgate.net/publication/373371022_The_Application_of_Mott's_Distribution_in_the_Fragmentation_of_Steel_Coaxial_Cylinders), [UN SaferGuard IATG 01.80 PDF](https://data.unsaferguard.org/iatg/en/IATG-01.80-Formulae-ammunition-management-IATG-V.3.pdf)

### F.3 대기 중 탄도 (항력 및 감속)

$$\mathbf{F}_d = -\frac{1}{2}\rho_{\text{air}} C_d(Ma)\,A_{\text{ref}}\,\|\mathbf{v}\|\,\mathbf{v}, \qquad \frac{d\mathbf{v}}{dt} = \mathbf{g} + \frac{\mathbf{F}_d}{m}$$
- $\rho_{\text{air}}$: 공기 밀도 ($\approx 1.2\text{ kg/m}^3$), $A_{\text{ref}}$: 투영 단면적 ($\text{m}^2$)
- $C_d(Ma)$: 마하수($Ma = \|\mathbf{v}\|/c_{\text{air}}$) 및 파편 형상별 항력계수 (구형 아음속 $\approx 0.47$, 초음속 $\approx 0.9 \sim 1.0$; 불규칙 파편은 통상 $1.0 \sim 1.5$ 범위로 근사 — 실험 조건에 따라 보정 필요).

---

## G. 충돌·관통 (★★★)

### G.1 탄체–표적 상호작용 (Alekseevskii–Tate 수정 베르누이 모델)

고속 침식 장봉(Long-rod) 탄체의 반무한 표적 관통을 기술하는 1D 준유체역학 지배 방정식입니다.

$$\frac{1}{2}\rho_p (v - u)^2 + Y_p = \frac{1}{2}\rho_t u^2 + R_t$$
$$\frac{dv}{dt} = -\frac{Y_p}{\rho_p l}, \qquad \frac{dl}{dt} = -(v - u), \qquad \frac{dp_{\text{pen}}}{dt} = u$$

- $\rho_p, \rho_t$: 탄체 및 표적 밀도 ($\text{kg/m}^3$)
- $v$: 탄체 후미 속도 ($\text{m/s}$), $u$: 관통 선단 속도 ($\text{m/s}$), $l$: 잔여 탄체 길이 ($\text{m}$), $p_{\text{pen}}$: 관통 깊이 ($\text{m}$)
- $Y_p$: 탄체 동적 유동응력 ($\text{Pa}$), $R_t$: 표적 관통 저항 ($\text{Pa}$, 통상 동적 항복강도의 $3 \sim 4$배 수준)
- **유체역학적 극한** ($v \gg \sqrt{2|R_t - Y_p|/\rho_p}$): $p_{\text{pen}} \approx L_0\sqrt{\rho_p / \rho_t}$.
- **출처**: [ResearchGate: Alekseevskii–Tate Model (2018)](https://www.researchgate.net/publication/317753030_Approximate_solutions_of_the_Alekseevskii-Tate_model_of_long-rod_penetration), [OSTI 6179763](https://www.osti.gov/servlets/purl/6179763)

### G.2 복합 장갑 층별 응답, 경사각 효과, 도탄 판정

- **경사각($\theta$, 법선 기준) 유효 두께 (Line-of-Sight)**: $T_{\text{LOS}} = T_0 / \cos\theta$.
- **층별 순차 응답**: 다층 장갑($k = 1, \dots, N$)은 각 층의 $(\rho_{t,k}, R_{t,k}, T_{\text{LOS},k})$를 순차 통과시키며, 층 출구에서의 잔여 속도 $v_{\text{res}}$와 잔여 길이 $l_{\text{res}}$를 다음 층의 초기 조건으로 전달합니다.
- **도탄 판정 (간이 기준)**: 경사각 $\theta$가 임계각 $\theta_{\text{crit}}$(탄체 형상·강도·속도비 함수)를 초과하거나, 접촉 시 법선 방향 압력이 표적 항복을 유발하지 못하고 접선 모멘트가 탄체를 회전시킬 때 도탄으로 판정합니다. 정밀 모드에서는 SPH/FEM 접촉으로 자동 재현됩니다.

### G.3 제트 형성과 관통 (외부 공식 연동 인터페이스)

제공하실 외부 수식을 바로 끼워 넣을 수 있도록 입출력 계약만 고정합니다.

| 구분 | 필드명 | 단위 (SI) | 설명 |
| :--- | :--- | :--- | :--- |
| **입력** | `jet_velocity_profile(z)` | $\text{m/s}$ | 축 방향 위치별 제트 속도 분포 ($v_{\text{tip}}, v_{\text{tail}}$) |
| **입력** | `jet_density`, `jet_radius(z)` | $\text{kg/m}^3$, $\text{m}$ | 제트 밀도 및 반경 분포 |
| **입력** | `standoff_distance` | $\text{m}$ | 이격 거리 |
| **입력** | `target_layers[]` | — | 각 층의 $(\rho_{t,k}, R_{t,k}, T_k, \theta_k)$ 배열 |
| **출력** | `penetration_depth(t)` | $\text{m}$ | 시간별 관통 깊이 |
| **출력** | `residual_jet_state` | — | 관통 후 잔여 제트 속도·질량·에너지 |

---

## J. 검증용 표준 문제 (★★★)

솔버 구현 후 아래 3개 해석해 벤치마크를 통과해야 다음 마일스톤으로 넘어갑니다. *(아래 $L_1 < 3\%$ 및 $\pm 5\%$는 초기 게이트 기준이며, 실제 구현 해상도와 인공 점성 계수에 따른 오차를 확인한 뒤 필요 시 조정합니다.)*

| 벤치마크 | 검증 대상 | 표준 초기 조건 (무차원/SI) | 초기 합격 게이트 기준 | 출처 |
| :--- | :--- | :--- | :--- | :--- |
| **1D Sod 충격관** | 압축성 유체 EOS, 인공점성, 충격파/접촉 불연속 포착 | 좌: $(\rho_L, P_L, u_L) = (1.0, 1.0, 0.0)$<br>우: $(\rho_R, P_R, u_R) = (0.125, 0.1, 0.0)$<br>$\gamma = 1.4$, $t = 0.2$ | 희박파·접촉 불연속·충격파 위치 및 밀도/압력 단차가 해석해와 $L_1$ 오차 $< 3\%$ | [Wikipedia: Sod shock tube](https://en.wikipedia.org/wiki/Sod_shock_tube), [Tellurion SPH Sod](https://tellurion.dev/playgrounds/bsc-y3s1/AST3014-sph-sod-shock-tube/index.html) |
| **Taylor 막대 충돌** | 대변형 소성(Johnson-Cook), Jaumann 응력 속도, SPH 고체 접촉 | 금속 원통 막대(길이 $L_0$, 반경 $R_0$)를 강체 벽면에 $v_0 = 150 \sim 300\,\text{m/s}$로 수직 충돌 | 최종 잔여 길이 $L_f / L_0$ 및 변형 풋(foot) 반경 $R_f / R_0$가 문헌 실험치와 $\pm 5\%$ 이내 | [Johnson & Cook (1983/1985) / OSTI](https://www.osti.gov/servlets/purl/15005327) |
| **Sedov–Taylor 점폭발** | 폭발 에너지 방출, 구면 충격파 전파, 에너지 보존 | 균일 매질($\rho_0 = 1.0, P_0 \approx 0$) 중심에 점에너지 $E_0$ 투입 | 충격파 반경 스케일링 $R(t) = \xi_0 (E_0 / \rho_0)^{1/5} t^{2/5}$ 및 파면 밀도비 $\frac{\gamma+1}{\gamma-1}$ 일치 | [NCSU VH-1 Benchmark](http://wonka.physics.ncsu.edu/pub/VH-1/bproblems.php) |

---

## 별도 부록 1: 검증된 재료 계수표 (교체 가능 JSON 블록 구조)

모든 재료는 **EOS + 강도(소성) + 파괴(손상)** 3개 블록으로 분리하여 외부 JSON에서 로드합니다.

### 1. 금속 재료 (AISI 4340 강철 & Al 6061-T6 알루미늄)

| 파라미터 | 기호 | SI 단위 | AISI 4340 강철 | Al 6061-T6 알루미늄 | 신뢰도 / 비고 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 기준 밀도 | $\rho_0$ | $\text{kg/m}^3$ | $7896$ | $2700$ | [문헌 검증] 강철은 문헌에 따라 $7830\text{–}7896$ |
| **전단 탄성계수** | $G$ | $\text{GPa}$ ($\times 10^9\text{ Pa}$) | $77.0$ | $26.0$ | [문헌 검증] Jaumann 응력 속도(C.2) 필수값 |
| 비열 | $c_p$ | $\text{J/(kg}\cdot\text{K)}$ | $477$ | $885 \sim 896$ | [문헌 검증] |
| 기준 / 용융 온도 | $T_r / T_m$ | $\text{K}$ | $293 / 1793$ | $293.2 / 925$ | [문헌 검증] Al 6061-T6 JC 세트 기준 $925\text{ K}$ |
| **Mie–Grüneisen** 음속 | $c_0$ | $\text{m/s}$ | $4569$ | $5240$ | [문헌 검증] |
| **Mie–Grüneisen** 기울기 | $s$ | — | $1.49$ | $1.40$ | [문헌 검증] |
| **Mie–Grüneisen** Grüneisen | $\Gamma_0$ | — | $2.17$ | $1.97$ | [문헌 검증] |
| **JC 강도** 항복 | $A$ | $\text{MPa}$ ($\times 10^6\text{ Pa}$) | $792$ | $324$ | [문헌 검증] |
| **JC 강도** 경화 계수 | $B$ | $\text{MPa}$ ($\times 10^6\text{ Pa}$) | $510$ | $114$ | [문헌 검증] |
| **JC 강도** 경화 지수 | $n$ | — | $0.26$ | $0.42$ | [문헌 검증] |
| **JC 강도** 속도 민감도 | $C$ | — | $0.014$ | $0.002$ | [문헌 검증] ($\dot{\varepsilon}_0 = 1.0\,\text{s}^{-1}$) |
| **JC 강도** 열연화 지수 | $m$ | — | $1.03$ | $1.34$ | [문헌 검증] |
| **JC 파괴** $D_1$ | $D_1$ | — | $0.05$ | $-0.77$ | [문헌 검증] |
| **JC 파괴** $D_2$ | $D_2$ | — | $3.44$ | $1.45$ | [문헌 검증] |
| **JC 파괴** $D_3$ | $D_3$ | — | $-2.12$ | $-0.47$ | [문헌 검증] $\sigma^* = \sigma_m / \sigma_{\text{eq}}$ 규약 |
| **JC 파괴** $D_4$ | $D_4$ | — | $0.002$ | $0.0$ | [문헌 검증] |
| **JC 파괴** $D_5$ | $D_5$ | — | $0.61$ | $1.60$ | [문헌 검증] |

- **출처 (AISI 4340)**: [Johnson & Cook 1983/1985 (iMechanica)](https://www.imechanica.org/node/9739), [PMC7792607 ($G=77\text{ GPa}$)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7792607/), [MPM 2021 ($G=77\text{ GPa}$)](https://mpm.spbstu.ru/userfiles/files/1-M_K_-Khan%2C-M_A_-Iqbal%2C-V_-Bratov%2C-N_F_-Morozov%2C-N_K_-Gupta.pdf), [HAL 04279018](https://hal.science/hal-04279018/document), [UNIMMA Table 4](https://journal.unimma.ac.id/mesi/article/download/13314/5908/53029).
- **출처 (Al 6061-T6)**: [OSTI 15005327](https://www.osti.gov/servlets/purl/15005327), [MDPI Impact Welding 2020 ($G=26\text{ GPa}, T_m=925\text{ K}$)](https://mdpi-res.com/bookfiles/book/3786/Impact_Welding_of_Materials.pdf?v=1792803904), [Loughborough Univ. Repository](https://repository.lboro.ac.uk/ndownloader/files/17186366/1), [ASME J. Fluids Eng.](https://asmedigitalcollection.asme.org/fluidsengineering/article/137/4/041101/371930/On-the-Fluidic-Response-of-Structures-in), [CSTAM](https://pubs.cstam.org.cn/article/id/6a6af832ca140b2c66e621e6).

---

### 2. 콘크리트 (Holmquist–Johnson–Cook 48 MPa 표준 콘크리트)

| 파라미터 | 기호 | SI 단위 | 값 | 신뢰도 |
| :--- | :--- | :--- | :---: | :--- |
| 밀도 / 전단·체적 계수 | $\rho_0$ / $G$ / $K$ | $\text{kg/m}^3$ / $\text{GPa}$ / $\text{GPa}$ | $2440$ / $14.86$ / $16.0$ | [문헌 검증] |
| 압축강도 / 인장강도 | $f'_c$ / $T$ | $\text{MPa}$ | $48.0$ / $4.0$ | [문헌 검증] |
| HJC 강도 상수 | $A, B, N, C, S_{\max}$ | — | $0.79, \; 1.60, \; 0.61, \; 0.007, \; 7.0$ | [문헌 검증] |
| 압궤 / 잠금 압력 | $p_{\text{crush}}$ / $p_{\text{lock}}$ | $\text{MPa}$ | $16.0$ / $800.0$ | [문헌 검증] |
| 압궤 / 잠금 체적변형률 | $\mu_{\text{crush}}$ / $\mu_{\text{lock}}$ | — | $0.001$ / $0.1$ | [문헌 검증] |
| 고압 EOS 다항식 계수 | $K_1, K_2, K_3$ | $\text{GPa}$ | $85, \; -171, \; 208$ | [문헌 검증] |
| 손상 상수 | $D_1, D_2, \varepsilon_{f,\min}$ | — | $0.04, \; 1.0, \; 0.01$ | [문헌 검증] |

- **출처**: [Altair Radioss MAT/LAW126 (HJC)](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/mat_law126_johnson_holmquist_concrete_starter_r.htm), [WIT Press SU04](https://www.witpress.com/Secure/elibrary/papers/SU04/SU04016FU.pdf), [LS-DYNA Theory Manual MAT 111](https://lsdyna.ansys.com/wp-content/themes/lsdyna/dynamat/pdfs/mat_111_theory.pdf).

---

### 3. 공기(이상기체) 및 기준 등가 TNT (JWL EOS)

| 매질 | 파라미터 | SI 값 | 출처 |
| :--- | :--- | :--- | :--- |
| **공기 (Ideal Gas)** | $\rho_0, R, p_0, c_v, \gamma$ | $1.2\,\text{kg/m}^3$, $287\,\text{J/(kg}\cdot\text{K)}$, $101{,}325\,\text{Pa}$, $717.1\,\text{J/(kg}\cdot\text{K)}$, $1.4$ | [ASCE Library JPSEA2](https://ascelibrary.com/doi/10.1061/JPSEA2.PSENG-2349) |
| **등가 TNT (JWL)** | $\rho_0, D_{CJ}, E_0$ | $1630\,\text{kg/m}^3$, $6930\,\text{m/s}$, $6.0\times 10^9\,\text{J/m}^3$ | [ASCE Library JPSEA2](https://ascelibrary.com/doi/10.1061/JPSEA2.PSENG-2349) |
| **등가 TNT (JWL)** | $A, B, R_1, R_2, \omega$ | $373.8\,\text{GPa}$, $3.747\,\text{GPa}$, $4.15$, $0.90$, $0.35$ | [ASCE Library JPSEA2](https://ascelibrary.com/doi/10.1061/JPSEA2.PSENG-2349), [MDPI](https://www.mdpi.com/2412-3811/11/1/26) |

---

## 별도 부록 2: 구현 순서 (4단계 마일스톤 로드맵)

각 마일스톤은 **검증 게이트 통과 후 다음 단계로 진입**하는 구조입니다.

| 단계 | 포함 모듈 | 완료 시 가능한 시연 및 검증 게이트 |
| :--- | :--- | :--- |
| **M1. 기반 + 2D 강체 코어 + 라이브 뷰 틀** | A(적분·SI·쿼터니언·공간분할), B(강체 충돌·쿨롱 마찰·XPBD 관절), JSON 재료 로더 스키마 | 블록 구조물 붕괴, 관절/로프 연결체 낙하 및 실시간 60 FPS 강체 충돌 시연 |
| **M2. 정밀 충돌 MVP + 검증 게이트** | C(보존법칙·Mie-Grüneisen·HJC 3구간 EOS·Johnson-Cook·파괴), D(SPH + 인공점성 + 인장보정), J(Sod·Taylor 검증) | **[게이트]** 1D Sod 충격관 및 Taylor 막대 충돌 검증 통과 후, 강철 탄체–알루미늄 판재 고속 관통 시연 |
| **M3. 폭발·파편·복합 관통** | E(프로그램 연소·JWL), F(Gurney·Mott·항력), G(Alekseevskii–Tate·복합 장갑·제트 인터페이스), J(Sedov–Taylor 검증) | **[게이트]** Sedov–Taylor 점폭발 검증 통과 후, 폭발 → 파편 비산 → 콘크리트/복합 장갑 관통 연동 시연 |
| **M4. 확장 물리·시각화** | B(철근 콘크리트 복합), C(열전도·이방성), D(FEM/MPM 커플링), H(유체·화염·천), I(스칼라장 컬러맵·단면 절단·슬로모션) | 응력·온도 단면 히트맵, 슬로모션 에너지 수지 그래프, 화염·연기 결합 최종 쇼케이스 |
