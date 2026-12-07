# AnyMo: Geometry-Aware Setup-Agnostic Modeling of Human Motion in the Wild

**Authors:** Baiyu Chen, Zechen Li, Wilson Wongso, Lihuan Li, Xiachong Lin, Hao Xue, Benjamin Tag, Flora Salim  
**Venue:** NeurIPS 2026  
**arXiv ID:** 2605.22715  
**Submitted:** May 21, 2026 (revised May 23, 2026)  
**URL:** https://arxiv.org/abs/2605.22715

---

## Summary

AnyMo is a geometry-aware framework for human motion modelling that generalises across arbitrary wearable IMU (Inertial Measurement Unit) sensing setups without retraining. Real-world IMU deployments vary enormously in body placement, sensor orientation, hardware, and sampling rate — making models learned on one setup brittle on another. AnyMo solves this by grounding the representation in body geometry rather than fixed sensor configurations.

## Problem

Existing human activity recognition (HAR) and motion modelling systems assume a fixed IMU setup (e.g., six sensors at wrist, ankle, waist, etc.). Changing any aspect of the sensing configuration — adding a sensor, moving it to a different body location, or using a different device — requires collecting new labelled data and retraining. This severely limits real-world deployability.

## Pipeline

AnyMo proceeds in four stages:

1. **Geometry-aware IMU simulation:** Using the Nymeria body mesh model, virtual IMUs are placed on body-surface vertices. Surface normals are derived from the template mesh, allowing the simulation of realistic IMU readings at any body location, regardless of whether that location appears in any training dataset.

2. **Setup-agnostic pre-training:** The body is modelled as a spatio-temporal graph. Each node represents an anatomical segment and stores its IMU signal window. A masked cross-view objective trains a graph encoder to predict full-body motion features from sparse, masked sensor observations. This forces the encoder to learn geometry-conditioned representations that do not depend on a specific sensor layout.

3. **Full-body tokenisation:** Multi-position IMU observations are compressed into compact full-body motion tokens using the pretrained graph encoder.

4. **Motion-language alignment:** The motion tokens are projected into the input space of a frozen LLM, enabling motion-language understanding tasks such as activity recognition, retrieval, and captioning.

## Results

AnyMo is evaluated on a large cross-dataset benchmark:

- **Zero-shot HAR** across 14 unseen wearable datasets: +11.7% average accuracy, +11.6% F1, +22.6% R@2 compared to prior methods.
- **Cross-modal retrieval:** +15.9% MRR for IMU-to-text retrieval, +28.6% MRR for text-to-IMU retrieval.
- **Zero-shot motion captioning:** +18.8% BERT-F1 improvement.

## Significance

AnyMo demonstrates that body geometry provides a universal coordinate system for IMU-based motion modelling. By simulating sensor readings from a body mesh rather than relying on a fixed hardware configuration, the system generalises to setups it has never seen during training. This has practical significance for healthcare, sports analytics, and human-computer interaction, where sensor configurations are highly variable in deployment.
