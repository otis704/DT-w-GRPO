# Online Finetuning Decision Transformers with Pure RL Gradients

This repository contains the PyTorch implementation of GRPO-DT and PPO-DT, which finetune pretrained Decision Transformers online using pure reinforcement learning gradients without hindsight return relabeling. Our implementation is based on [Online Decision Transformer (ODT)](https://github.com/facebookresearch/online-dt).

## Dependencies

We largely follow the dependencies of the original ODT implementation. Create the Conda environment using the provided configuration:

```bash
conda env create -f conda_env.yml
conda activate odtgrpo
```

The AntMaze data preparation script also requires:

```bash
python -m pip install icecream tqdm
```

Install MuJoCo 2.1 and configure `mujoco-py` as required by the legacy [D4RL](https://github.com/rail-berkeley/d4rl) environments. Ensure that the MuJoCo and system library paths are configured for your machine.

If you encounter a `GLIBCXX` library error, try adding the Conda library directory to `LD_LIBRARY_PATH`. If TensorBoard raises a protobuf compatibility error, try `protobuf==3.20.0`.

## Dataset Preparation

The offline datasets are provided by [D4RL](https://github.com/rail-berkeley/d4rl). 
From the repository root:

```bash
cd data
python download_d4rl_gym_datasets.py       # MuJoCo
python download_d4rl_advanced.py           # Adroit
python download_d4rl_antmaze_datasets.py    # AntMaze
cd ..
```

The scripts save the processed trajectories as `data/<env>.pkl`. Only the dataset corresponding to the selected environment is required for a training run.

## Training

The following commands illustrate offline pretraining followed by online finetuning on `hopper-medium-v2`:

```bash
# GRPO-DT
python main.py --algo GRPO --env hopper-medium-v2 --seed 20

# PPO-DT
python main.py --algo PPO --env hopper-medium-v2 --seed 20
```

Use `--env` to select a D4RL task and `--seed` to change the random seed. The examples use the code defaults; for paper experiments, configure the environment-specific hyperparameters as reported in the paper. Run `python main.py --help` for all available arguments.

Training logs and checkpoints are saved under `exp/` by default. To monitor training:

```bash
tensorboard --logdir exp
```

## Citation

If you find our work useful in your research, please cite:

@misc{luo2026onlinefinetuningdecisiontransformers,
      title={Online Finetuning Decision Transformers with Pure RL Gradients}, 
      author={Junkai Luo and Yinglun Zhu},
      year={2026},
      eprint={2601.00167},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2601.00167}, 
}

## Acknowledgments

Our implementation is based on
[Online Decision Transformer (ODT)](https://github.com/facebookresearch/online-dt).
We thank the authors for making their code publicly available.

## License

This repository is licensed under CC BY-NC 4.0.
See [LICENSE.md](LICENSE.md) for details.