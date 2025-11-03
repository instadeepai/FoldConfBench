"""Runner for AF2 Inference with MSA-sampling Methods."""
import argparse
import logging
import os
import random
from pathlib import Path
from shutil import copytree
from typing import Callable

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

import run_pretrained_openfold
from config.config_schema import MSAConfig
from utils import cluster_msa, mutate_to_alanine, select_residues
from openfold.config import model_config
from openfold.utils.script_utils import load_models_from_command_line, parse_fasta

ALLOWED_MSA_SAMPLING_METHODS = ['normal_run', 'dropout','cfold_clustering', 'masking', 'subsampling', 'clustering', 'alanine_mutation']


def set_random_seeds(seed: int) -> Callable:
    """Set random seed to make sure that the models initialized in different processes are the same.

    Args:
        seed (int): random seed
    """
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Fixing seeds to Dataloader workers.

    def worker_init_fn(x: int) -> None:
        np.random.seed((seed, x))
        random.seed(seed)
        torch.manual_seed(seed)

    return worker_init_fn


def update_args(args: MSAConfig) -> MSAConfig:
    """Update config dictionary.

    Args:
        args (MSAConfig): Initial dictionary.

    Returns:
        args (MSAConfig): Updated dictionary.
    """
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(exist_ok=True, parents=True)

    # Copy inputs into output directory so that MSA alterations are done there.
    copytree(args.input_dir, args.output_dir / "inputs")
    args.input_dir = args.output_dir / "inputs"
    args.fasta_dir = Path(args.input_dir) / "fasta"
    args.alignment_dir = Path(args.input_dir) / "alignments"
    args.template_mmcif_dir = Path(args.input_dir) / "templates"
    args.jax_param_path = os.path.join(
            "openfold", "resources", "params",
            "params_" + args.config_preset + ".npz"
        )
    args.openfold_checkpoint_path = ""
    args.random_seed = int(args.random_seed)
    args.model_generator = None

    if args.msa_sampling_method == 'cfold_clustering':
        args.config_preset = 'cfold'

    return args


def preload_models(args: MSAConfig) -> argparse.Namespace:
    """Preload the models to avoid loading the checkpoint for each seed.

    Args: 
        args (MSAConfig): Running configuration.

    Returns:
        args (argparse.Namespace): Updated dictionary with model runners.
    """
    config = model_config(
        args.config_preset, 
        long_sequence_inference=args.long_sequence_inference,
        use_deepspeed_evoformer_attention=args.use_deepspeed_evoformer_attention,
    )
    #args = argparse.Namespace(**args)

    args.model_generator = list(load_models_from_command_line(
            config,
            args.model_device,
            args.openfold_checkpoint_path,
            args.jax_param_path,
            args.output_dir
    ))
    args.model_generator = [[model, out_dir] for (model, out_dir) in args.model_generator]
    return args


@hydra.main(config_path="config/", config_name="config", version_base=None)
def main(cfg: MSAConfig) -> None:
    """Main function.

    Args:
        cfg (MSAConfig): Running configuration.
    """
    default_cfg = OmegaConf.structured(MSAConfig)
    args = OmegaConf.merge(default_cfg, cfg)
    args = argparse.Namespace(**args)

    logging.basicConfig()
    logger = logging.getLogger(__file__)
    logger.setLevel(level=logging.INFO)

    if args.msa_sampling_method not in ALLOWED_MSA_SAMPLING_METHODS:
        raise ValueError(f"msa_sampling_method must be in {ALLOWED_MSA_SAMPLING_METHODS}")

    args = update_args(args)
    set_random_seeds(args.random_seed)

    args = preload_models(args)
    main_output_dir = args.output_dir

    logger.info(f"Method chosen {args.msa_sampling_method}")
    if args.msa_sampling_method == "normal_run" or args.msa_sampling_method == "dropout":
        run_pretrained_openfold.main(args)

    elif args.msa_sampling_method == 'subsampling':
        for i in range(args.n_samples):
            args.msa_sampling_seed = i
            args.output_postfix = str(i)
            run_pretrained_openfold.main(args)

    elif args.msa_sampling_method == 'masking':
        for i in range(args.n_samples):
            args.msa_masking_seed = i
            args.output_postfix = str(i)
            run_pretrained_openfold.main(args)

    elif args.msa_sampling_method == 'cfold_clustering':
        i = 0
        clusters = [16, 32, 64, 128, 256, 512, 1024, 5120] # Values extracted from CFold paper.
        for num_cluster in clusters : 
            for _ in range(args.n_samples // len(clusters)):
                args.msa_sampling_seed = i
                args.max_msa_clusters = num_cluster
                args.output_postfix = str(i)
                run_pretrained_openfold.main(args)
                i += 1

    elif args.msa_sampling_method == "clustering":
        for msa_dir in Path(args.alignment_dir).iterdir():
            if msa_dir.is_dir():
                msa_file = next(msa_dir.iterdir())
                cluster_msa(msa_file, args.alignment_dir, args.fasta_dir)

        run_pretrained_openfold.main(args)
    
    elif args.msa_sampling_method == "alanine_mutation":
        # Mutation scan can be long to compute, hence we want to be able to reuse a previous scan result.
        # If mutation scan already computed, simply run each prediction without computing the scan after.
        if (main_output_dir / "inputs" / "mutation_scan").exists():
            logger.info("Mutation scan already run")
            run_pretrained_openfold.main(args)

        else:
            # Do a first run with one model.
            logger.info("Running mutation scan ...")
            args.output_postfix = "first_run"
            run_pretrained_openfold.main(args)
            args.output_postfix = None

            for fasta_file in args.fasta_dir.iterdir():
                target_id = fasta_file.stem
                first_run_pdb = [f for f in (main_output_dir / "predictions").iterdir() if target_id in f.stem and "first_run" in f.stem][0]

                # Scan first run prediction and select residues to mutate.
                res_mutate, res_no = select_residues(first_run_pdb, main_output_dir / "mutation_scan" / target_id)
                msa_file = args.alignment_dir / target_id / f"{target_id}.a3m"
                mutate_to_alanine(msa_file, Path(args.input_dir), res_mutate, res_no)

                # Remove initial fasta file from input dir to avoid repeating first run inference.
                (args.fasta_dir / f"{msa_file.stem}.fasta").unlink()

        run_pretrained_openfold.main(args)

if __name__ == "__main__":
    main()
