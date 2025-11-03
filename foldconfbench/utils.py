"""MSA sampling methods."""
import argparse
import copy
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from Bio import SeqIO
from Bio.Seq import MutableSeq, Seq
import Bio.PDB as BP
import numpy as np
import pandas as pd
from polyleven import levenshtein
from sklearn.cluster import DBSCAN
from tqdm import tqdm


logging.basicConfig()
logger = logging.getLogger(__file__)
logger.setLevel(level=logging.INFO)

def load_fasta(file: str) -> List:
    """Load and read fasta file.

    Code adapted from : https://github.com/HWaymentSteele/AF_Cluster/blob/main/scripts/ClusterMSA.py
    Original paper: https://www.nature.com/articles/s41586-023-06832-9

    Args:
        file (str): Path to fasta file.
    
    Returns:
        IDs (List): List of IDs contained in the fasta file.
        seqs (List): List of sequences contained in the fasta file.
    """
    seqs, IDs =[], []
    with open(file) as handle:
            for record in SeqIO.parse(handle, "fasta"):
                seq = ''.join([x for x in record.seq])
                IDs.append(record.id)
                seqs.append(seq)
    return IDs, seqs

def write_fasta(names: List[str], seqs: List[str], outfile='tmp.fasta') -> None:
    """Write a fasta file.

    Code adapted from : https://github.com/HWaymentSteele/AF_Cluster/blob/main/scripts/ClusterMSA.py
    Original paper: https://www.nature.com/articles/s41586-023-06832-9

    Args:
        names (List[str]): List of IDs to be written in the fasta file.   
        seqs (List[str]): List of sequences to be written in the fasta file. 
        outfile (str): Path to fasta file.
    """
    with open(outfile,'w') as f:
        for nm, seq in list(zip(names, seqs)):
            f.write(">%s\n%s\n" % (nm, seq))

def msa_masking(feature_dict: Dict[str, Any], msa_mask_fraction: float, seed: int = 42) -> Dict[str, Any]:
    """MSA random masking of AFSample2.

    Some columns of the MSA tensor are randomly masked (residue set to 'X').
    AFSample2 paper: https://www.biorxiv.org/content/10.1101/2024.05.28.596195v1
    Inspired from AFSample2 code: https://github.com/iamysk/AFsample2/

    Args:
        feature_dict (Dict[str, Any]): AF2 features dictionary.
        msa_mask_fraction (float): Fraction of msa columns that are randomly masked.
        seed (int): Seed used to sample the masked columns. Default 42.

    Returns:
        rand_fd (Dict[str, Any]): AF2 features dictionary with masked msa columns.
    """
    np.random.seed(seed)
    rand_fd = copy.deepcopy(feature_dict)
    nres = rand_fd['msa'].shape[1]
    columns_to_randomize = np.random.choice(range(0, nres), size=int(nres * msa_mask_fraction),
                                            replace=False)  # Without replacement
    randomized_array = rand_fd['msa']

    for col in columns_to_randomize:
        randomized_array[1:, col] = np.array([20] * (rand_fd['msa'].shape[0] - 1))  # Replace MSA columns with X (20)
    rand_fd['msa'] = randomized_array
    return rand_fd

def consensusVoting(seqs: List[str]) -> List[str]:
    """Find the consensus sequence among a list of sequences.

    Code adapted from : https://github.com/HWaymentSteele/AF_Cluster/blob/main/scripts/ClusterMSA.py
    Original paper: https://www.nature.com/articles/s41586-023-06832-9

    Args:
        seqs (List[str]): List of sequences.

    Returns:
        consensus (str): Consensus sequence.
    """
    consensus = ""
    residues = "ACDEFGHIKLMNPQRSTVWY-"
    n_chars = len(seqs[0])
    for i in range(n_chars):
        baseArray = [x[i] for x in seqs]
        baseCount = np.array([baseArray.count(a) for a in list(residues)])
        vote = np.argmax(baseCount)
        consensus += residues[vote]

    return consensus

def encode_seqs(seqs: List[str], max_len: int, alphabet: Optional[str] = None):
    """One-hot sequence encoding.

    Code adapted from : https://github.com/HWaymentSteele/AF_Cluster/blob/main/scripts/ClusterMSA.py
    Original paper: https://www.nature.com/articles/s41586-023-06832-9

    Args:
        seqs (List[str]): List of sequences.
        max_len (int): Maximum sequence length.
        alphabet (Optional[str]): Amino-acid alphabet.
    
    Returns:
        (np.ndarray): Encoded sequences, shape = (n_seqs, max_len*len(alphabet)).
    """
    if alphabet is None:
        alphabet = "ACDEFGHIKLMNPQRSTVWY-"
    
    arr = np.zeros([len(seqs), max_len, len(alphabet)])
    for j, seq in enumerate(seqs):
        for i,char in enumerate(seq):
            for k, res in enumerate(alphabet):
                if char==res:
                    arr[j,i,k]+=1
    return arr.reshape([len(seqs), max_len*len(alphabet)])

def cluster_msa(input_msa_file: Path, output_dir: Path, fasta_dir: Path, n_controls:int = 10,
                eps_val: Optional[float] = None, gap_cutoff: float = 0.25, min_eps: float = 3.0,
                max_eps: float = 20.0, eps_step: float = 0.5, min_samples: int = 3) -> None:
    """Cluster original MSA using DBSCAN algorithm.

    1. Scan is performed on a subset of MSAs to find the correct eps value.
    2. DBSCAN is applied using eps and the output clusters are stored.
    3. Create control clusters sampled uniformly, of size 10/100.

    Code adapted from : https://github.com/HWaymentSteele/AF_Cluster/blob/main/scripts/ClusterMSA.py
    Original paper: https://www.nature.com/articles/s41586-023-06832-9

    Args:
        input_msa_file (Path): Path to original MSA (fasta/a3m).
        output_dir (Path): Output directory.
        fasta_dir (Path): Fasta files directory.
        n_controls (int): Number of control MSAs to generate. Default 10.
        eps_val (float | None): Use single value for eps instead of scanning. Default None.
        gap_cutoff (float): Remove sequences with gaps representing more than this frac of seq.
        min_eps (float): Min epsilon value to scan for DBSCAN. Default 3.
        max_eps (float): Max epsilon value to scan for DBSCAN. Default 20.
        eps_step (float): step for epsilon scan for DBSCAN. Default 0.5.
        min_samples (int): Default min_samples for DBSCAN. Default 3 (recommended no lower than that).
    """
    output_dir.mkdir(exist_ok=True, parents=True)
    target_id = input_msa_file.stem
    fasta_file = fasta_dir / f"{target_id}.fasta"

    if not fasta_file.exists():
        raise NameError(f"Fasta and MSA input files must have the same name {target_id}")

    _, target_seq = load_fasta(str(fasta_file))

    IDs, seqs = load_fasta(input_msa_file)

    seqs = [''.join([x for x in s if x.isupper() or x == '-']) for s in seqs]  # remove lowercase letters in alignment

    df = pd.DataFrame({'SequenceName': IDs, 'sequence': seqs})

    query_ = df.iloc[:1]
    df = df.iloc[1:]

    L = len(df.sequence.iloc[0])
    N = len(df)

    df['frac_gaps'] = [x.count('-') / L for x in df['sequence']]

    former_len = len(df)
    df = df.loc[df.frac_gaps < gap_cutoff]

    new_len = len(df)
    logger.info("%d seqs removed for containing more than %d%% gaps, %d remaining" % (
    former_len - new_len, int(gap_cutoff * 100), new_len))
    ohe_seqs = encode_seqs(df.sequence.tolist(), max_len=L)

    n_clusters = []
    eps_test_vals = np.arange(min_eps, max_eps + eps_step, eps_step)

    if eps_val is None:  # performing scan
        logger.info('eps\tn_clusters\tn_not_clustered')

        for eps in eps_test_vals:

            testset = encode_seqs(df.sample(frac=0.25).sequence.tolist(), max_len=L)
            clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(testset)
            n_clust = len(set(clustering.labels_))
            n_not_clustered = len(clustering.labels_[np.where(clustering.labels_ == -1)])
            logger.info('%.2f\t%d\t%d' % (eps, n_clust, n_not_clustered))
            n_clusters.append(n_clust)
            if eps > 10 and n_clust == 1:
                break

        eps_to_select = eps_test_vals[np.argmax(n_clusters)]
    else:
        eps_to_select = eps_val

    # perform actual clustering

    clustering = DBSCAN(eps=eps_to_select, min_samples=min_samples).fit(ohe_seqs)

    logger.info('Selected eps=%.2f' % eps_to_select)

    logger.info("%d total seqs" % len(df))

    df['dbscan_label'] = clustering.labels_

    clusters = [x for x in df.dbscan_label.unique() if x >= 0]
    unclustered = len(df.loc[df.dbscan_label == -1])

    logger.info('%d clusters, %d of %d not clustered (%.2f)' % (len(clusters), unclustered, len(df), unclustered / len(df)))

    avg_dist_to_query = np.mean([1 - levenshtein(x, query_['sequence'].iloc[0]) / L for x in
                                 df.loc[df.dbscan_label == -1]['sequence'].tolist()])
    logger.info('avg identity to query of unclustered: %.2f' % avg_dist_to_query)

    avg_dist_to_query = np.mean([1 - levenshtein(x, query_['sequence'].iloc[0]) / L for x in
                                 df.loc[df.dbscan_label != -1]['sequence'].tolist()])
    logger.info('avg identity to query of clustered: %.2f' % avg_dist_to_query)

    cluster_metadata = []
    for clust in clusters:
        tmp = df.loc[df.dbscan_label == clust]

        cs = consensusVoting(tmp.sequence.tolist())

        avg_dist_to_cs = np.mean([1 - levenshtein(x, cs) / L for x in tmp.sequence.tolist()])
        avg_dist_to_query = np.mean([1 - levenshtein(x, query_['sequence'].iloc[0]) / L for x in tmp.sequence.tolist()])

        tmp = pd.concat([query_, tmp], axis=0)

        cluster_metadata.append({'cluster_ind': clust, 'consensusSeq': cs, 'avg_lev_dist': '%.3f' % avg_dist_to_cs,
                                 'avg_dist_to_query': '%.3f' % avg_dist_to_query, 'size': len(tmp)})

        sub_out_dir = output_dir / f"{target_id}_{str(clust)}"
        sub_out_dir.mkdir(exist_ok=True, parents=True)
        out_msa_file = sub_out_dir / f"{sub_out_dir.stem}.a3m"

        write_fasta([sub_out_dir.stem], target_seq,
                    outfile = str(fasta_dir / f"{out_msa_file.stem}.fasta"))
        write_fasta(tmp.SequenceName.tolist(), tmp.sequence.tolist(),
                    outfile=str(out_msa_file))

    logger.info('writing 10 size-10 uniformly sampled clusters')
    for i in range(n_controls):
        tmp = df.sample(n=10)
        tmp = pd.concat([query_, tmp], axis=0)

        sub_out_dir = output_dir / f"U10-{target_id}_{str(i)}"
        sub_out_dir.mkdir(exist_ok=True, parents=True)
        out_msa_file = sub_out_dir / f"{sub_out_dir.stem}.a3m"

        write_fasta([sub_out_dir.stem], target_seq,
                    outfile = str(fasta_dir / f"{out_msa_file.stem}.fasta"))
        write_fasta(tmp.SequenceName.tolist(), tmp.sequence.tolist(),
                    outfile=str(out_msa_file))

    if len(df) > 100:
        logger.info('writing 10 size-100 uniformly sampled clusters')
        for i in range(n_controls):
            tmp = df.sample(n=100)
            tmp = pd.concat([query_, tmp], axis=0)
            sub_out_dir = output_dir / f"U100-{target_id}_{str(i)}"
            sub_out_dir.mkdir(exist_ok=True, parents=True)
            out_msa_file = sub_out_dir / f"{sub_out_dir.stem}.a3m"

            write_fasta([sub_out_dir.stem], target_seq,
                        outfile = str(fasta_dir / f"{out_msa_file.stem}.fasta"))
            write_fasta(tmp.SequenceName.tolist(), tmp.sequence.tolist(),
                        outfile=str(out_msa_file))

    outfile = str(output_dir) + f"/{target_id}_clustering_assignments.tsv"
    logger.info('wrote clustering data to %s' % outfile)
    df.to_csv(outfile, index=False, sep='\t')

    metad_outfile = str(output_dir) + f"/{target_id}_cluster_metadata.tsv"
    logger.info('wrote cluster metadata to %s' % metad_outfile)
    metad_df = pd.DataFrame.from_records(cluster_metadata)
    metad_df.to_csv(metad_outfile, index=False, sep='\t')

def select_residues(input_pdb_path: Path, output_dir: Path, window: int = 10, proximity: float = 4.0) -> Tuple[List[List[int]], int]:
    """Select residues based on the predicted coordinates from a standard AF2 run.

    Code: https://github.com/RSvan/SPEACH_AF/blob/main/SPEACH_AF_scan.ipynb
    Paper: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010483
    
    Args:
        input_pdb_path (Path): Input path to initial AF2 prediction.
        output_dir (Path): Output directory where selection result is saved.
        window (int): Size of the sliding window. Default 10.
        proximity (float): Distance cutoff. Default 4.0.

    Returns:
        res_use (List[List[int]]): List of residues to mutate to alanine.
        res_no (int): Number of residue windows.
    """
    # Create output_directory if does not exist.
    output_dir.mkdir(exist_ok=True, parents=True)
    target_id = input_pdb_path.stem

    # read in pdb
    parser = BP.PDBParser()
    data = parser.get_structure('mod', str(input_pdb_path))
    model = data.get_models()
    models = list(model)
    chains = list(models[0].get_chains())
    residue = list(chains[0].get_residues())

    # get all atom positions
    positions = []
    residue_list = []
    nor = len(residue)
    for m in range(nor):
        atoms = list(residue[m].get_atoms())
        noa = len(atoms)
        for n in range(noa):
            residue_list = np.append(residue_list, residue[m].get_full_id()[3][1])
            positions.append(atoms[n].get_vector().get_array())

    # calculate the distance matrix for all atoms
    nop = len(positions)
    pdist = np.zeros([nop, nop])
    for m in range(nop):
        temp = positions[m] - positions
        pdist[m, :] = np.sqrt(temp[:, 0] ** 2 + temp[:, 1] ** 2 + temp[:, 2] ** 2)

    # determine the residues to scan over and the interacting partners and write to file
    b_factor = []
    for m in range(0, nor):
        if residue[m].has_id("CA"):
            CA = residue[m]["CA"]
            b_factor.append(CA.get_bfactor())
    mb = np.mean(b_factor)
    test = np.where(b_factor > mb)[0]
    nor = test[-1] - test[0]
    start = test[0]
    res_no, res_rem = divmod(nor, window)
    res_use = []
    f = open(str(output_dir  /  f'{target_id}_residues.txt'), 'w')
    f.write('{} - {}\n'.format(test[0], test[-1]))
    for p in range(0, res_no):
        res_to_use = []
        min_res = p * window + start + min(residue_list)
        max_res = p * window + start + window + min(residue_list)
        min_res_pos = np.where(residue_list[:] == min_res)[0][0]
        max_res_pos = np.where(residue_list[:] == max_res)[0][-1]
        for m in range(min_res_pos, max_res_pos):
            temp_dist = np.where(pdist[m, :] < proximity)[0]
            for n in range(len(temp_dist)):
                temp_res = int(residue_list[temp_dist[n]])
                if not (min_res - 4 <= temp_res <= max_res + 4):
                    res_to_use.append(int(residue_list[m]))
                    res_to_use.append(temp_res)
        res_to_use = np.unique(res_to_use).tolist()
        res_use.append(res_to_use)
        f.write('{:02} -- {}-{}: {}\n'.format(p + 1, min_res, max_res, res_to_use))
    for p in range(res_no, res_no + 1):
        res_to_use = []
        min_res = max_res + 1
        max_res = min_res + res_rem - 1
        min_res_pos = np.where(residue_list[:] == min_res)[0][0]
        max_res_pos = np.where(residue_list[:] == max_res)[0][-1]
        for m in range(min_res_pos, max_res_pos):
            temp_dist = np.where(pdist[m, :] < proximity)[0]
            for n in range(len(temp_dist)):
                temp_res = int(residue_list[temp_dist[n]])
                if not (min_res - 4 <= temp_res <= max_res + 4):
                    res_to_use.append(int(residue_list[m]))
                    res_to_use.append(temp_res)
        res_to_use = np.unique(res_to_use).tolist()
        res_use.append(res_to_use)
        f.write('{:02} -- {}-{}: {}\n'.format(p + 1, min_res, max_res, res_to_use))
    f.close()
    return res_use, res_no

def mutate_to_alanine(input_msa_path: Path, output_dir: Path, res_use: List[int], res_no: int) -> None:
    """Mutate selected residues in the original MSA to alanine.

    Code: https://github.com/RSvan/SPEACH_AF/blob/main/SPEACH_AF_scan.ipynb
    Paper:https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010483

    Args:
        input_msa_path (Path): Path to original MSA alignment.
        output_dir (Path): Output directory for the mutated MSA and fasta files.
        res_use (List): List of residues to be mutated.
        res_no (int): Number of residue windows.
    """
    fasta_dir = output_dir / "fasta"
    alignment_dir = output_dir / "alignments"

    target_id = input_msa_path.stem
    fasta_file = fasta_dir / f"{target_id}.fasta"

    if not fasta_file.exists():
        raise NameError(f"Fasta and MSA input files must have the same name {target_id}")

    _, target_seq = load_fasta(str(fasta_file))

    # read in MSA
    # check for hashtag on first line
    f = open(str(input_msa_path), 'r')
    first = f.readline()
    f.close()
    if first[0] == '#':
        hash_there = True
    else:
        hash_there = False
    records = list(SeqIO.parse(str(input_msa_path), "fasta"))

    '''
    # save unmodified MSA
    alidatac = copy.deepcopy(records)
    lines = []
    if hash_there:
        lines.append(first)
    nos = len(alidatac)
    for m in range(nos):
        lines.append('>' + alidatac[m].description + '\n')
        lines.append(alidatac[m].seq.__str__() + '\n')
    out = "".join(lines)
    output_file = output_dir + output_base + '_{:02}.a3m'.format(0)
    with open(output_file, "w") as tmp_upload:
        tmp_upload.writelines(out)
    '''
    logger.info(f"SLIDING WINDOW AND CHANGE MSA over {str(res_no)} windows")
    # step over sliding window and change MSA
    for p in tqdm(range(0, res_no + 1)):
        res_c = np.array(res_use[p])
        no_res = len(res_c)
        change_to = ''
        for _ in range(0, no_res):
            change_to += 'A'
        alidatac = copy.deepcopy(records)
        nos = len(alidatac)
        lines = []
        if hash_there:
            lines.append(first)

        for m in range(0, nos):
            temp = alidatac[m].seq.__str__()
            ltemp = len(temp)
            words = zip(temp[0:].upper(), temp[0:])
            isup = [int(i == j) for i, j in words]
            count = 0
            for n in range(0, ltemp):
                count = count + isup[n]
                if np.isin(count, res_c):
                    inds = np.where(res_c == count)[0][0]
                    if temp[n] != '-' and isup[n]:
                        temp = temp[:n] + change_to[inds] + temp[n + 1:]
            alidatac[m].seq = Seq(temp)

            lines.append('>' + alidatac[m].description + '\n')
            lines.append(alidatac[m].seq.__str__() + '\n')

        out = "".join(lines)
        sub_out_dir = alignment_dir / f"{target_id}_{str(p+1)}"
        sub_out_dir.mkdir(exist_ok=True, parents=True)
        out_msa_file = sub_out_dir / f"{sub_out_dir.stem}.a3m"
        with open(out_msa_file, "w") as tmp_upload:
            tmp_upload.writelines(out)

        write_fasta([sub_out_dir.stem], target_seq,
                        outfile = str(fasta_dir / f"{out_msa_file.stem}.fasta"))
    f.close()
