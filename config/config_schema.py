"""Config schema for the MSA sampling runner."""
from dataclasses import dataclass, field
from pathlib import Path

from typing import Optional
from hydra.core.config_store import ConfigStore

def empty_path_field():
    return field(default=Path(""))

def empty_str_field():
    return field(default="")

@dataclass
class MSAConfig:
    # Data parameters
    input_dir: Path = empty_path_field()
    output_dir: Path = empty_path_field()
    alignment_dir: Path = empty_path_field()
    fasta_dir: Path = empty_path_field()
    template_mmcif_dir: Path = empty_path_field()

    # Method parameters
    random_seed: int = field(default=42)
    msa_sampling_method: str = field(default="normal_run")  # 'normal_run', 'dropout', 'masking', 'subsampling', 'clustering', 'alanine_mutation', 'cfold_clustering'
    n_samples: int = field(default=1)
    max_extra_msa: int = field(default=16)
    max_msa_clusters: int = field(default=16)
    msa_mask_fraction: float = field(default=0.3)

    # Model run parameters
    config_preset: str = field(default="model_2_ptm")  # In the paper, we use 'model_2_ptm' or 'cfold' (cfold_clustering)
    skip_relaxation: bool = field(default=True)
    model_device: str = field(default="cuda:0")
    use_template: bool = field(default=False)
    use_precomputed_alignments: bool = field(default=True)

    # Other parameters
    cpus: int = field(default=1)
    checkpoint_dir: str = empty_str_field()
    long_sequence_inference: bool = field(default=False)
    use_single_seq_mode: bool = field(default=False)
    save_outputs: bool = field(default=False)
    output_postfix: Optional[str] = field(default=None)
    preset: str = field(default="full_dbs")
    data_random_seed: Optional[int] = field(default=None)
    multimer_ri_gap: int = field(default=200)
    trace_model: bool = field(default=False)
    subtract_plddt: bool = field(default=False)
    cif_output: bool = field(default=False)
    experiment_config_json: str = empty_str_field()
    use_deepspeed_evoformer_attention: bool = field(default=False)

    # Database paths (with empty defaults)
    mgnify_database_path: str = empty_str_field()
    pdb70_database_path: str = empty_str_field()
    pdb_seqres_database_path: str = empty_str_field()
    uniref30_database_path: str = empty_str_field()
    uniref90_database_path: str = empty_str_field()
    uniclust30_database_path: str = empty_str_field()
    uniprot_database_path: str = empty_str_field()
    bfd_database_path: str = empty_str_field()

    # Binary paths (with empty defaults)
    jackhmmer_binary_path: str = empty_str_field()
    hhblits_binary_path: str = empty_str_field()
    hhsearch_binary_path: str = empty_str_field()
    hmmsearch_binary_path: str = empty_str_field()
    hmmbuild_binary_path: str = empty_str_field()
    kalign_binary_path: str = empty_str_field()

    # Other paths (with empty defaults)
    max_template_date: str = empty_str_field()
    obsolete_pdbs_path: str = empty_str_field()
    release_dates_path: str = empty_str_field()
    jax_param_path: str = empty_str_field()
    openfold_checkpoint_path: str = empty_str_field()

# Register the config schema with Hydra
cs = ConfigStore.instance()
cs.store(name="config_schema", node=MSAConfig)
