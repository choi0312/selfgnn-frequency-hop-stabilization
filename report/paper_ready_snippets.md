# Paper-ready Text Snippets

## Method Description

We introduce a lightweight interval-level frequency adapter for SelfGNN. The adapter is inserted after the interval-level recurrent encoder and before interval-level self-attention, leaving the original short-term graph propagation, sequence branch, personalized self-augmented learning objective, and ranking loss unchanged. The FFT branch is designed to capture global frequency patterns across temporal graph intervals, while the DWT branch models local time-frequency fluctuations that may arise from abrupt short-term behavioral changes or noisy interactions.

## Result Description

On the Yelp full dataset, we evaluate SelfGNN, SelfGNN+FFT, SelfGNN+DWT, and SelfGNN+FFT+DWT under 2-hop and 3-hop graph propagation. While the original 2-hop SelfGNN achieves the strongest absolute NDCG@10, the hybrid FFT+DWT adapter improves the 3-hop SelfGNN baseline from 0.1876 to 0.1945 in NDCG@10, corresponding to a relative improvement of 3.68%. This suggests that frequency-aware interval correction is particularly useful for stabilizing higher-hop graph propagation.

## Recommended Caption for Architecture Figure

Figure X. Overview of the proposed frequency-enhanced SelfGNN. The FFT/DWT adapter is inserted after the interval-level LSTM and before interval-level self-attention, preserving the original graph propagation, sequence modeling, and self-augmented learning components.

## Recommended Caption for Main Result Figure

Figure X. Performance comparison on the Yelp full dataset under 2-hop and 3-hop graph propagation. The FFT+DWT hybrid improves the 3-hop SelfGNN baseline, indicating that frequency-aware correction can mitigate higher-hop degradation.
