# SelfGNN + FFT/DWT Main Experiment Report

## 1. Experimental Setup

- Dataset: Yelp full processed dataset from the official SelfGNN repository
- Backbone: TensorFlow-compatible original SelfGNN implementation
- Frequency modules: FFT, DWT, FFT+DWT
- Insertion point: after interval-level LSTM and before interval-level multi-head self-attention
- Graph propagation hops: 2-hop and 3-hop
- Total runs: 4 models × 2 hop settings = 8 runs
- Main metrics: HR@10, NDCG@10, HR@20, NDCG@20

## 2. Main Findings

### Best absolute performance

The best NDCG@10 is achieved by **SelfGNN 2-hop**:

- HR@10: 0.3670
- NDCG@10: 0.2047
- HR@20: 0.5137
- NDCG@20: 0.2417

### 3-hop stabilization effect

Original SelfGNN decreases from 2-hop to 3-hop:

- SelfGNN 2-hop NDCG@10: 0.2047
- SelfGNN 3-hop NDCG@10: 0.1876
- ΔNDCG@10: -0.0171

The FFT+DWT hybrid improves the 3-hop baseline:

- SelfGNN 3-hop NDCG@10: 0.1876
- SelfGNN+FFT+DWT 3-hop NDCG@10: 0.1945
- Relative NDCG@10 improvement: 3.68%
- Relative HR@10 improvement: 1.37%

## 3. Interpretation

The results suggest that the proposed frequency-aware module does not uniformly improve all hop settings. In particular, SelfGNN 2-hop remains the strongest absolute configuration. However, the FFT+DWT hybrid shows a clear benefit in the 3-hop setting, where original SelfGNN suffers from performance degradation. This indicates that global frequency filtering from FFT and local time-frequency correction from DWT can jointly stabilize higher-hop graph propagation.

## 4. Recommended Paper Claim

The safest claim is:

> The proposed FFT+DWT interval adapter improves SelfGNN under the 3-hop graph propagation setting, suggesting that frequency-aware correction can mitigate higher-hop degradation and help exploit higher-order collaborative signals more effectively.

## 5. Claim Boundary

The following claims should be avoided or stated cautiously:

- DWT alone consistently improves SelfGNN.
- FFT/DWT improves every hop setting.
- The proposed method outperforms the original 2-hop SelfGNN in absolute NDCG@10.
- The improvement is purely due to denoising without further diagnostic evidence.

## 6. Main Result Table

| Model           | Freq.   |   Hop |   Best Epoch |   HR@10 |   NDCG@10 |   HR@5 |   NDCG@5 |   HR@20 |   NDCG@20 |
|:----------------|:--------|------:|-------------:|--------:|----------:|-------:|---------:|--------:|----------:|
| SelfGNN         | none    |     2 |          150 |  0.3670 |    0.2047 | 0.2468 |   0.1659 |  0.5137 |    0.2417 |
| SelfGNN+FFT     | fft     |     2 |          141 |  0.3676 |    0.2034 | 0.2478 |   0.1649 |  0.5109 |    0.2396 |
| SelfGNN+DWT     | dwt     |     2 |          141 |  0.3354 |    0.1854 | 0.2256 |   0.1500 |  0.4719 |    0.2198 |
| SelfGNN+FFT+DWT | fft_dwt |     2 |          150 |  0.3610 |    0.2033 | 0.2446 |   0.1658 |  0.5030 |    0.2392 |
| SelfGNN         | none    |     3 |          129 |  0.3440 |    0.1876 | 0.2259 |   0.1495 |  0.4816 |    0.2223 |
| SelfGNN+FFT     | fft     |     3 |          138 |  0.3351 |    0.1827 | 0.2198 |   0.1456 |  0.4853 |    0.2205 |
| SelfGNN+DWT     | dwt     |     3 |          150 |  0.3295 |    0.1812 | 0.2166 |   0.1449 |  0.4796 |    0.2190 |
| SelfGNN+FFT+DWT | fft_dwt |     3 |          141 |  0.3487 |    0.1945 | 0.2377 |   0.1587 |  0.4931 |    0.2309 |

## 7. Improvement Over Same-Hop SelfGNN Baseline

| Model           | Freq.   |   Hop |   HR@10 |   NDCG@10 |   HR@20 |   NDCG@20 |   ΔHR@10 |   ΔNDCG@10 |   Rel. HR@10 (%) |   Rel. NDCG@10 (%) |
|:----------------|:--------|------:|--------:|----------:|--------:|----------:|---------:|-----------:|-----------------:|-------------------:|
| SelfGNN         | none    |     2 |  0.3670 |    0.2047 |  0.5137 |    0.2417 |   0.0000 |     0.0000 |           0.0000 |             0.0000 |
| SelfGNN+FFT     | fft     |     2 |  0.3676 |    0.2034 |  0.5109 |    0.2396 |   0.0006 |    -0.0013 |           0.1635 |            -0.6351 |
| SelfGNN+DWT     | dwt     |     2 |  0.3354 |    0.1854 |  0.4719 |    0.2198 |  -0.0316 |    -0.0193 |          -8.6104 |            -9.4284 |
| SelfGNN+FFT+DWT | fft_dwt |     2 |  0.3610 |    0.2033 |  0.5030 |    0.2392 |  -0.0060 |    -0.0014 |          -1.6349 |            -0.6839 |
| SelfGNN         | none    |     3 |  0.3440 |    0.1876 |  0.4816 |    0.2223 |   0.0000 |     0.0000 |           0.0000 |             0.0000 |
| SelfGNN+FFT     | fft     |     3 |  0.3351 |    0.1827 |  0.4853 |    0.2205 |  -0.0089 |    -0.0049 |          -2.5872 |            -2.6119 |
| SelfGNN+DWT     | dwt     |     3 |  0.3295 |    0.1812 |  0.4796 |    0.2190 |  -0.0145 |    -0.0064 |          -4.2151 |            -3.4115 |
| SelfGNN+FFT+DWT | fft_dwt |     3 |  0.3487 |    0.1945 |  0.4931 |    0.2309 |   0.0047 |     0.0069 |           1.3663 |             3.6780 |

## 8. Hop Delta Table

| Model           |   ΔHR@10 (3-hop - 2-hop) |   ΔNDCG@10 (3-hop - 2-hop) |   ΔHR@20 (3-hop - 2-hop) |   ΔNDCG@20 (3-hop - 2-hop) |
|:----------------|-------------------------:|---------------------------:|-------------------------:|---------------------------:|
| SelfGNN         |                  -0.0230 |                    -0.0171 |                  -0.0321 |                    -0.0194 |
| SelfGNN+FFT     |                  -0.0325 |                    -0.0207 |                  -0.0256 |                    -0.0191 |
| SelfGNN+DWT     |                  -0.0059 |                    -0.0042 |                   0.0077 |                    -0.0008 |
| SelfGNN+FFT+DWT |                  -0.0123 |                    -0.0088 |                  -0.0099 |                    -0.0083 |
