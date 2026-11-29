# FELID

This is the implementation of FELID: A Flexible and Efficient Design for
Transformer Fine-Tuning over Encrypted Data.

## Structure

- [CPU_core](CPU_core/README.md): CPU implementation of the core algorithms and tests.
- [GPU_core](GPU_core/README.md): GPU implementation of the core algorithms and tests.
- [e2e_experiment_GPU](e2e_experiment_GPU/README.md): an end-to-end encrypted fine-tuning experiment.
- [Plaintext](Plaintext/README.md): continued pretraining for a kernel attention model.


## Getting started

```bash
git clone https://github.com/LWEpsilon-FHE/FELID.git
cd FELID
```

## Citation

```
@article{zhang2026felid,
  title={Felid: A Flexible and Efficient Design for Transformer Fine-Tuning over Encrypted Data},
  author={Zhang, Linru and Sim, Jun Jie and Wang, Xiangning and Zhong, Jiahao and Zhou, Kaiyu and Ye, Huanyi and Zheng, Yongsen and Song, Lushan and Liang, Xiaojian and Liu, Yingting and others},
  journal={arXiv preprint arXiv:2611.27175},
  year={2026}
}
```

