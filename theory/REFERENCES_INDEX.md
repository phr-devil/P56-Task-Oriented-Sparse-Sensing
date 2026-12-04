# 既有参考文献索引（T05-C冻结）

以下为T01–T04原报告中的文献条目原样汇总（同一文献可能在不同阶段重复，以保留出处和当时的差额判断）。未重新联网或核验链接，URL及书目信息须在正式引用前核实。原报告的早期研究建议不是当前授权。


## 56_sub_T01/T01_THEORY.md

原文：7. 文献差额（公开页面/摘要检索，非完整系统综述）

- Blackwell/Goel–DeGroot, Comparison of Experiments and Information Measures, https://doi.org/10.1214/AOS/1176344790 （Bayes决策风险与信息序）；经典。
- Das & Kempe, Approximate Submodularity and its Applications, JMLR 2018, https://jmlr2020.csail.mit.edu/papers/v19/16-534.html；早期条件 suppressor/次模性 https://david-kempe.com/publications/regression.pdf （本次仅检索摘录，未做全文核证）。
- Chamon & Ribeiro, Approximate Supermodularity Bounds for Experimental Design, NeurIPS 2017, https://papers.nips.cc/paper_files/paper/2017/hash/0d9095b0d6bbe98ea0c9c02b11b59ee3-Abstract.html；Kalman sensor selection https://arxiv.org/abs/1912.03799。MSE非次模与噪声条件下近似保证已存在。
- Submodularity issues in value-of-information-based sensor placement, RESS 2019, https://www.sciencedirect.com/science/article/pii/S0951832017306270。最直接竞争：VoI 非次模/预算布局已研究。
- Krause et al., Robust Submodular Observation Selection, JMLR 2008, https://www.jmlr.org/papers/v9/krause08b.html。鲁棒布局、传感器故障场景已有。
- Greedy selection of sensors with measurements under correlated noise, 2024, https://doi.org/10.1186/s13634-024-01127-1。相关噪声布局已有。
- Covert et al., SAGE, NeurIPS 2020, https://papers.neurips.cc/paper/2020/hash/c7bf0b7c1a86d5eb3be2c722cf2cf746-Abstract.html。损失相关的变量价值及交互已有。
- Williamson et al., Algorithm-agnostic variable importance, JASA 2023, https://pmc.ncbi.nlm.nih.gov/articles/PMC10652709/。预测能力与交叉拟合推断已有。
- Cawley & Talbot, JMLR 2010, https://jmlr.csail.mit.edu/papers/v11/cawley10a.html。选择偏差、有限样本验证过拟合已有。
- Partial Information Decomposition review/example, https://www.mdpi.com/1099-4300/17/5/3501；净交互与 PID 不同，不声称唯一互补/冗余分量。
- Multilinear extension, https://theory.stanford.edu/~jvondrak/CS369P/lec17.pdf （检索摘录）；可靠性多项式属于已知数学。
- Optimal Algorithms for Improving Pressure-Sensitive Mat Centre of Pressure Measurements, Sensors 2025, https://doi.org/10.3390/s25051283；Optimizing Sensor Number and Placement for Accurate and Robust CoP Estimation on Instrumented Insoles, Sensors 2026, https://doi.org/10.3390/s26092723；压力硬件任务驱动布局已有。
- Posture Estimation from Tactile Signals Using a Masked Forward Diffusion Model, https://pmc.ncbi.nlm.nih.gov/articles/PMC12389855/。稀疏压力姿态已有，不直接等同本项目的条件价值迁移。


## 56_sub_T02/T02_THEORY.md

原文：7. Literature and novelty boundary (targeted public search, not systematic review)

- Hsu et al., The Double-Edged Nature of the Rashomon Set for Trustworthy Machine Learning, ICML 2026, https://proceedings.mlr.press/v306/hsu26a.html — directly anticipates near-optimal solution multiplicity as robustness opportunity/risk and small distribution-shift stability. Different objects (learned model sets vs task measurement layouts), but broad idea NOT novel.
- Krause, Singh, Guestrin, Near-Optimal Sensor Placements in Gaussian Processes, JMLR 2008, https://www.jmlr.org/papers/v9/krause08a.html — MI sensor placement, robust failure/model uncertainty already included. T01 VoI non-submodularity and robust observation selection remain direct competition.
- Compound optimal design of experiments – Semidefinite Programming formulations, https://doi.org/10.1007/s11081-025-10001-4 — constraints on efficiency, minmax and compound designs already established. Do not claim ε-constraint as invention.
- Optimal experimental design: from design point to design region, https://doi.org/10.1007/s00362-025-01725-7 — design regions, investigate exact scope before novelty claim.
- Generating optimal and near-optimal solutions to facility location problems, https://doi.org/10.1177/2399808320930241 — discrete spatial alternatives and near-optimal sets known.
- Robust optimal sensor configuration using the value of information, https://doi.org/10.1002/stc.3143 — modeling/measurement uncertainties and changes to preferred placement. Also Robust Optimal Experimental Design Accounting for Sensor Failure, https://arxiv.org/abs/2604.14497 (preprint); Reliability-Aware Robust Optimization for Multi-Type Sensor Placement Under Sensor Failures, https://doi.org/10.3390/buildings16051024 — failure-aware optimization known.
- Sensor Selection for Estimation with Correlated Measurement Noise, TU Delft record https://research.tudelft.nl/en/publications/sensor-selection-for-estimation-with-correlated-measurement-noise/ — arbitrary correlation information matrix, convex relaxation/greedy; task-weighted spectral sensitivity must distinguish from classic linear estimation and OED.
- Optimal experimental design: Formulations and computations, https://arxiv.org/abs/2407.16212 — modern OED survey; use as baseline map.
- Gautier et al., Optimizing Sensor Number and Placement for Accurate and Robust Center of Pressure Estimation on Instrumented Insoles, Sensors 2026, https://doi.org/10.3390/s26092723 — count/placement trade-off, critical inflection point and frequency analysis. Pressure-sensitive mat CoP design https://doi.org/10.3390/s25051283 — geometry optimization. Distinguish JAPI pose task and perturbation-specific reliability.
- Equivalence testing and chance constraint validation are known: https://pmc.ncbi.nlm.nih.gov/articles/PMC13486523/ (TOST, practical margin); https://doi.org/10.1177/02783649261464639 (binomial sample-based chance constraint validation).


## 56_sub_T03/T03_THEORY.md

原文：7. Literature overlap and actual novelty boundary (targeted search; mostly abstracts/metadata, no full-text priority claim)

- Balunović et al., Certifying Geometric Robustness of Neural Networks, NeurIPS 2019, https://proceedings.neurips.cc/paper/2019/hash/f7fa6aca028e7ff4ef62d75ed025fe76-Abstract.html: sound geometric transformation relaxations, DeepG. Direct threat to claiming spatial certification is new.
- Mohapatra et al., Semantify-NN, CVPR 2020, https://doi.org/10.1109/CVPR42600.2020.00032: semantic transformations and model-agnostic verification; compare transformation handling, not just additive noise.
- Singla & Feizi, Second-Order Provable Defenses against Adversarial Attacks, ICML 2020, https://proceedings.mlr.press/v119/singla20a.html: Hessian curvature-based robustness.
- Entesari & Fazlyab, HiTaB, L4DC 2026, https://proceedings.mlr.press/v331/entesari26a.html: hierarchy of Taylor bounds, Hessian Lipschitz propagation, branch-and-bound. Very close to proposed smooth-output bounds; generic higher-order certification not novel.
- de Montbrun & Gerchinovitz, Certified Multifidelity Zeroth-Order Optimization, https://doi.org/10.1137/23M1591086: certified multifidelity black-box optimization, cost bounds. Generic interval screening and cheap/full evaluation not novel.
- Krause et al., Robust Submodular Observation Selection, JMLR 2008, https://www.jmlr.org/papers/v9/krause08b.html: robust observation selection and cost constraints, greedy issues; check submodular assumptions before using SATURATE.
- Attia, Leyffer, Munson, Robust A-Optimal Experimental Design for Sensor Placement in Bayesian Linear Inverse Problems, https://doi.org/10.1137/24M1667543: robust inverse design under misspecified prior and measurement uncertainties. T02 robust design overlap.
- Precise and robust shape sensing considering sensor placement and measurement uncertainties, 2025, https://www.sciencedirect.com/science/article/abs/pii/S026382232500491X; Optimal Sensor Placement for Reliable Virtual Sensing Using Modal Expansion and Information Theory, https://pmc.ncbi.nlm.nih.gov/articles/PMC8153162/ : sensor placement measurement uncertainty and utility variation with sensor count; relevant comparisons.
- Posture Estimation from Tactile Signals Using a Masked Forward Diffusion Model, https://pmc.ncbi.nlm.nih.gov/articles/PMC12389855/: sparse/noisy pressure to pose; distinguish model-centric robustness vs fixed-decoder physical measurement layout design.


## 56_sub_T03_increment/T03_INCREMENT_THEORY.md

原文：7. 竞争文献与原创差额（定向检索，不是完整优先权调查）

- Rabitz & Aliş 1999, General foundations of high-dimensional model representations, https://collaborate.princeton.edu/en/publications/general-foundations-of-high-dimensional-model-representations/ ：anchored/cut-HDMR、ANOVA已有，直接威胁低阶输出代理首创性。
- Sundararajan et al., ICML 2020, Shapley Taylor Interaction Index, https://proceedings.mlr.press/v119/sundararajan20a.html ：高阶有限差分归因；Shapley平均不同于固定物理布局干预，但不能宣称交互分解新颖。
- Janizek et al., JMLR 2021, Integrated Hessians, https://jmlr.org/papers/v22/20-1223.html ：二阶神经网络交互归因。
- Yeh et al., NeurIPS 2019, On the (In)fidelity and Sensitivity of Explanations, https://papers.nips.cc/paper_files/paper/2019/hash/a7471fdc77b3435276507cc8f2dc2569-Abstract.html ：扰动分布定义的归因保真，适合比较直接局部代理。
- Zhou et al. 2026, Data-driven sensor placement for predictive applications: a Correlation-Assisted Attribution Framework, https://www.nature.com/articles/s44488-026-00011-1 ：最接近传感器归因设计，聚类相关输入后解释，现实动力系统；重点全文核查是否涉及局部/共模扰动风险和输出合成。仅已有公开摘要及页面片段，不认定无重叠。
- Matejcik 1995, Using Common Random Numbers for Indifference-Zone Selection and Multiple Comparisons in Simulation, https://pubsonline.informs.org/doi/10.1287/mnsc.41.12.1935；2001 New Procedures to Select the Best Simulated System Using Common Random Numbers https://pubsonline.informs.org/doi/10.1287/mnsc.47.8.1133.10229 ：相关选择、配对预算/置信已有成熟方法。
- Robust sensor placement for signal extraction (IEEE TSP 2021) 及 Greedy selection of sensors with measurements under correlated noise (2024) https://link.springer.com/article/10.1186/s13634-024-01127-1 ：相关噪声/增益不确定性与传感布局先例。继承T01/T02/T03相关文献。


## 56_sub_T04/T04_THEORY.md

原文：8. 最接近文献差额（2026-12-03 定向检索；公开页面/摘要，不冒称全文原创性确认）

- Owen (1972) Multilinear Extensions of Games, https://doi.org/10.1287/mnsc.18.5.64 ：多线性扩展及随机集合期望为经典结果；T04-1不主张原创。
- Rabitz & Aliş (1999), General foundations of high-dimensional model representations, https://collaborate.princeton.edu/en/publications/general-foundations-of-high-dimensional-model-representations/ ：高维输入输出层级分解与低阶代理已有，T03/T04交互分解不单独作为新方法。
- Sundararajan et al. (ICML 2020) Shapley Taylor Interaction Index, https://proceedings.mlr.press/v119/sundararajan20a.html ：高阶集合差分与交互归因，T04曲率是直接相关数学工具。
- Janizek et al. (JMLR 2021), https://jmlr.org/papers/v22/20-1223.html ：Integrated Hessians，二阶神经网络特征交互先例；区别是实际物理扰动与欧氏任务损伤，而非解释指数。
- Bach (2013) Learning with Submodular Functions: A Convex Optimization Perspective：凹基数函数的次模性为经典。T04-4是有条件的尖锐识别区间应用，不主张首证。需要全文查针对可靠性端点约束的直接先例。
- Krause et al. (JMLR 2008), https://www.jmlr.org/papers/v9/krause08b.html ：鲁棒次模观测选择及传感器失效，普通鲁棒重排非原创。
- Submodularity issues in value-of-information-based sensor placement (2019), https://www.sciencedirect.com/science/article/pii/S0951832017306270 ：VoI传感布局非次模直接近邻。
- Peherstorfer et al., Optimal Model Management for Multifidelity Monte Carlo Estimation, https://doi.org/10.1137/15M1046472 ；Gorodetsky等，https://arxiv.org/abs/1811.04988 ：多保真控制变量与预算分配已充分研究。T04的专门输出锚定是候选代理，不是控制变量新理论。
- Precise and robust shape sensing considering sensor placement and measurement uncertainties (2025), https://www.sciencedirect.com/science/article/pii/S026382232500491X ：测量不确定性下的布局与任务准确性近邻。
