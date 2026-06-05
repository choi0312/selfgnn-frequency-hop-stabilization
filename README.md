
# SelfGNN + FFT/DWT: 고차 Graph Propagation 안정화 실험

> Frequency-aware SelfGNN extension for stabilizing higher-hop graph propagation in sequential recommendation.

**SelfGNN: Self-Supervised Graph Neural Networks for Sequential Recommendation**을 기반으로, FFT/DWT 기반의 lightweight interval adapter가 고차 graph propagation에서 발생할 수 있는 성능 저하를 완화할 수 있는지 검토한 연구 실험입니다.

본 프로젝트의 목적은 SelfGNN의 **temporal interval representation**에 주파수 영역의 보정 신호를 추가했을 때 2-hop 및 3-hop graph propagation에서 어떤 변화가 나타나는지 분석하는 것입니다.

---

## 요약

SelfGNN은 시간 구간별 short-term graph를 구성하고, GNN propagation을 통해 short-term collaborative signal을 학습합니다. 그러나 graph propagation hop을 늘리면 noise propagation 또는 representation smoothing이 발생할 수 있습니다.

본 프로젝트는 이를 완화하기 위해 interval-level representation에 다음 adapter를 삽입했습니다.

- **FFT adapter**: interval representation의 global frequency pattern을 보정
- **DWT adapter**: local time-frequency fluctuation을 보정
- **FFT+DWT hybrid adapter**: global frequency correction과 local time-frequency correction을 결합

실험 결과, 원본 SelfGNN 2-hop이 전체적으로 가장 높은 NDCG@10을 기록했습니다. 그러나 **3-hop 설정에서는 FFT+DWT hybrid adapter가 원본 SelfGNN 3-hop보다 높은 성능**을 보였으며, 이는 frequency-aware interval correction이 higher-hop propagation degradation을 완화할 가능성을 보여줍니다.

---

## 제안 구조

본 프로젝트는 원본 SelfGNN의 graph propagation, sequence branch, self-augmented learning loss, ranking loss는 유지하고, **interval-level LSTM 이후, interval-level self-attention 이전**에 lightweight frequency adapter만 삽입했습니다.

<img width="1349" height="699" alt="image" src="https://github.com/user-attachments/assets/387f69bb-093e-4c47-8e4e-2bcdb10d139c" />



---

## 실험 설정

| 항목 | 설정 |
|---|---|
| Dataset | Yelp full processed dataset |
| Backbone | Original SelfGNN TensorFlow-compatible implementation |
| Graph intervals | 12 |
| Graph propagation | 2-hop, 3-hop |
| Models | SelfGNN, SelfGNN+FFT, SelfGNN+DWT, SelfGNN+FFT+DWT |
| Metrics | HR@5/10/20, NDCG@5/10/20 |
| Runs | 4 models × 2 hops = 8 runs |

---

## 주요 결과

| Model | Hop | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---:|---:|---:|---:|---:|
| SelfGNN | 2 | **0.3670** | **0.2047** | **0.5137** | **0.2417** |
| SelfGNN+FFT | 2 | 0.3676 | 0.2034 | 0.5109 | 0.2396 |
| SelfGNN+DWT | 2 | 0.3354 | 0.1854 | 0.4719 | 0.2198 |
| SelfGNN+FFT+DWT | 2 | 0.3610 | 0.2033 | 0.5030 | 0.2392 |
| SelfGNN | 3 | 0.3440 | 0.1876 | 0.4816 | 0.2223 |
| SelfGNN+FFT | 3 | 0.3351 | 0.1827 | 0.4853 | 0.2205 |
| SelfGNN+DWT | 3 | 0.3295 | 0.1812 | 0.4796 | 0.2190 |
| SelfGNN+FFT+DWT | 3 | **0.3487** | **0.1945** | **0.4931** | **0.2309** |

---

## NDCG@10 비교

![NDCG@10](figures/figure_2b_main_ndcg10.png)

---

## 3-hop 안정화 효과

원본 SelfGNN은 2-hop에서 3-hop으로 갈 때 성능이 감소했습니다.

    SelfGNN 2-hop NDCG@10 = 0.2047
    SelfGNN 3-hop NDCG@10 = 0.1876

반면 FFT+DWT hybrid adapter는 3-hop setting에서 원본 3-hop SelfGNN보다 높은 성능을 보였습니다.

    SelfGNN 3-hop NDCG@10 = 0.1876
    SelfGNN+FFT+DWT 3-hop NDCG@10 = 0.1945
    Relative improvement = +3.68%

![Hop Delta NDCG@10](figures/figure_4b_hop_delta_ndcg10.png)

---

## 결과 해석

이 결과는 FFT/DWT가 모든 setting에서 SelfGNN을 개선한다는 뜻은 아닙니다. 실제로 원본 SelfGNN 2-hop은 전체 실험 중 가장 높은 NDCG@10을 기록했습니다.

그러나 3-hop setting에서는 FFT+DWT hybrid가 원본 SelfGNN 3-hop을 개선했습니다. 이는 frequency-aware interval correction이 higher-hop graph propagation에서 발생할 수 있는 degradation을 완화하는 데 도움이 될 수 있음을 보여줍니다.

따라서 본 프로젝트의 주장은 다음과 같습니다.

> FFT+DWT interval adapter는 SelfGNN의 모든 설정을 개선하지는 않지만, 3-hop graph propagation에서 성능 저하를 완화하고 higher-order collaborative signal을 더 안정적으로 활용할 가능성을 보여준다.

---

## 연구적 가치

본 실험의 가치는 단순한 성능 향상보다 다음에 있습니다.

1. SelfGNN에서 3-hop propagation이 2-hop보다 불안정할 수 있음을 확인했습니다.
2. FFT+DWT hybrid가 3-hop 성능 저하를 일부 완화했습니다.
3. 원본 구조를 크게 바꾸지 않는 lightweight adapter 방식으로 효과를 검토했습니다.
4. frequency-domain modeling이 temporal graph-based sequential recommendation에서 higher-hop stabilization 방향으로 활용될 수 있음을 보였습니다.

---

## Repository Structure

    .
    ├── README.md
    ├── SelfGNN_Proposal.ipynb
    ├── scripts/
    │   ├── run_8runs_tfcompat_resume.py
    │   ├── main.py
    │   ├── model.py
    │   ├── Params.py
    │   ├── DataHandler.py
    │   └── Utils/
    ├── figures/
    │   ├── figure_1_architecture.png
    │   ├── figure_2b_main_ndcg10.png
    │   ├── figure_4b_hop_delta_ndcg10.png
    │   └── figure_5_ndcg_heatmap.png
    ├── tables/
    │   ├── table_1_main_results.csv
    │   ├── table_1_main_results.tex
    │   ├── table_2_improvement_over_selfgnn.csv
    │   └── table_3_hop_delta.csv
    ├── report/
    │   ├── experiment_report.md
    │   ├── paper_ready_snippets.md
    │   └── experiment_metadata.json
    ├── results/
    │   └── main_8runs_tfcompat_results.csv
    └── artifacts/
        └── submit.zip

---

## 실행 방법

본 저장소는 Colab A100 환경에서 실행한 proposal-level 실험을 정리한 것입니다.

Priority runs:

    python run_8runs_tfcompat_resume.py \
      --project_dir /content/drive/MyDrive/SelfGNN_FFT_DWT_Yelp \
      --run_set priority \
      --epochs 150 \
      --seed 2024 \
      --skip_completed 1

Remaining runs:

    python run_8runs_tfcompat_resume.py \
      --project_dir /content/drive/MyDrive/SelfGNN_FFT_DWT_Yelp \
      --run_set remaining \
      --epochs 150 \
      --seed 2024 \
      --skip_completed 1

---

## 산출물

최종 산출물은 `artifacts/submit.zip`에 포함되어 있습니다.

주요 파일:

    report/experiment_report.md
    report/paper_ready_snippets.md
    report/experiment_metadata.json

    tables/table_1_main_results.tex
    tables/table_2_improvement_over_selfgnn.tex
    tables/table_3_hop_delta.tex

    figures/figure_1_architecture.pdf
    figures/figure_2b_main_ndcg10.pdf
    figures/figure_4b_hop_delta_ndcg10.pdf
    figures/figure_5_ndcg_heatmap.pdf

---

## 한계점

본 프로젝트는 proposal-level 실험입니다.

현재 한계는 다음과 같습니다.

1. Yelp 단일 데이터셋에서만 실험했습니다.
2. 단일 seed 결과입니다.
3. FFT/DWT adapter는 interval-level representation에만 삽입했습니다.
4. DWT 단독은 baseline보다 낮은 성능을 보였습니다.
5. 전체 최고 성능은 여전히 원본 SelfGNN 2-hop입니다.
6. 핵심 기여는 universal improvement가 아니라 3-hop propagation stabilization입니다.

---

## Acknowledgement

본 프로젝트는 공식 SelfGNN 구현을 기반으로 합니다.

Original repository:

https://github.com/HKUDS/SelfGNN

SelfGNN paper:

    @article{liu2024selfgnn,
      title={SelfGNN: Self-Supervised Graph Neural Networks for Sequential Recommendation},
      author={Liu, Yuxi and Xia, Lianghao and Huang, Chao},
      journal={arXiv preprint arXiv:2405.20878},
      year={2024}
    }

---

## Summary

본 저장소는 SelfGNN에 FFT/DWT 기반 interval adapter를 삽입했을 때의 효과를 분석한 연구 실험입니다. 결과적으로 frequency module은 모든 setting을 개선하지는 않았지만, FFT+DWT hybrid는 3-hop setting에서 SelfGNN baseline을 개선했습니다. 이는 frequency-aware interval correction이 temporal graph-based sequential recommendation에서 higher-hop propagation을 안정화하는 유망한 방향임을 시사합니다.
