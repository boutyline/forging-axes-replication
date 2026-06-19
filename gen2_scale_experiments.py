"""Methods to run and analyze simulations based on scales, designed to test performance
of different measures of scale quality.
NOTE: older simulations are now in gen2_scale_experiments_legacy.py. 
    This file contains the experiments used in the SMR RnR (as of 12/28/24).

    AGB 12/2024
"""

# from gen2_wordnet import get_antonyms_of_synonyms, get_synonyms_of_antonyms
import gen2_scales
import pandas as pd
import numpy as np

#import multiprocessing
#multiprocessing.set_start_method('fork')

from tqdm.autonotebook import tqdm

import seaborn as sns
import matplotlib.pyplot as plt
import math
import random
from collections.abc import Sequence
import warnings

from hdw_utils.logger import make_module_logger, NoScreenLogging

logger = make_module_logger("gen2_scale_experiments")



############################################################################################################
############                        TOP-LEVEL SIMULATION CALLS                              ################
############################################################################################################


def make_random_subscales_bytag_loop(scales: gen2_scales.ScaleSet,
                                     include_tags: list[str],
                                     repetitions: int,
                                     keep_core: bool = True,
                                     scale_len: "int|list[int]" = 20,
                                     description=""):
    """Obsolete; use make_random_subscales_bytagseq_loop instead.
        Top-level function for creating random short subsets of long scales by easytag (NOT sampled sequentially).
        Analogous to make_random_subscales_bytag_loop but tag filtering is applied only once at the start of the sims.
        (Also see partially_randomize_scaleset_loop for non-tag-based randomization.)
    Args:
        scales (gen2_scales.ScaleSet): The original scaleset
        include_tags (list[str]): Tags to include in the random subset
        repetitions (int): Number of repetitions for each tag selection
        keep_core (bool): Whether to keep the core scales
        scale_len (int|list[int]): Length of each randomly generated scale. If this is a list, each scale length is 
            randomly determined by sampling from this list.
        description (str): Description to include in each new scaleset
    Returns:
        dict[tuple[str,int], gen2_scales.ScaleSet]: Dictionary of randomly created scalesets
    """
    logger.warning("make_random_subscales_bytag_loop is obsolete; use make_random_subscales_bytagseq_loop instead.")
    if not isinstance(scale_len, Sequence):
        scale_len = [scale_len]
    logger.info(
        f"make_random_subscales_bytag_loop: tags: {include_tags}, reps: {repetitions}, length(s): {scale_len})"
    )
    subset_scales = scales.subset_by_easytag(include_tags)

    subsims = {}
    for rep_i in tqdm(range(repetitions), desc="Repetitions"):
        cur_scale_len = random.choice(scale_len)
        sampled_df, _ = randomly_partition_scales_n(subset_scales.df,
                                                    cur_scale_len,
                                                    keep_core=keep_core)
        logstr = [
            description,
            f"... randomly subset to {cur_scale_len} with tags {include_tags}"
        ]
        subsims[(tuple(include_tags),
                 rep_i)] = rejoin_into_scaleset(subset_scales,
                                                sampled_df,
                                                pd.DataFrame(),
                                                logstr=logstr)
    return subsims


def make_random_subscales_bytagseq_loop(
        scales: "gen2_scales.ScaleSet",
        tag_seq: dict[str, int],
        repetitions: int,
        strict_morph_seq: bool = False,
        keep_core: bool = True,
        randomly_replace_kwds: "None|float|list[float]" = None,
        randomly_flip_kwds: "None|float|list[float]" = None,
        randomly_shuffle_kwds: "None|float|list[float]" = None,
        description: str = ""
) -> "dict[tuple[str, int], gen2_scales.ScaleSet]":
    """
    Top-level function for creating random short subsets of long scales, sampled sequentially
        by tag sequence.
    Analogous to make_random_subscales_bytag_loop but each tag is sampled separately and sequentially within each scale.
        This allows for more control over the sampling process, such as requiring strict_morph_seq = True 
        and supporting multiple|concatenated|tag values.
    Args:
        scales (gen2_scales.ScaleSet): The original scaleset
        tag_seq (dict[str, int]): Dict where keys are tags and values are the number of rows to sample for each tag.
        repetitions (int): Number of repetitions for each tag selection
        strict_morph_seq (bool): If True, morphs can be are included in the sample only if their original source is in the sample.
        keep_core (bool): Whether to always keep the core scales
        randomly_replace_kwds (None|float|list[float]): If not None, randomly replace keywords in the sampled scales.
            If it is a float, it is the probability of the distortion taking place.
            If it is a list, its first two elements are interpreted as a range with [0] = min and [1] == max, 
             and the probability is drawn uniformly from within that range. 
        randomly_flip_kwds (None|float|list[float]): If not None, randomly flip keywords in the sampled scales.
            See randomly_replace_kwds for details. 
        randomly_shuffle_kwds (None|float|list[float]): If not None, randomly shuffle keywords on one side of each of the scales.
            Rows are selected randomly with probability given by randomly_shuffle_kwds.
            See randomly_replace_kwds for details.
        description (str): Description to include in each new scaleset
    
    Returns:
        dict[tuple[str, int], gen2_scales.ScaleSet]: Dictionary of randomly created scalesets
    """
    logger.info(
        f"Making subscales by tag_seq. tag_seq: {tag_seq}, reps: {repetitions}, strict : {strict_morph_seq})"
    )
    logger.info(f"p_replace: {randomly_replace_kwds}, p_flip: {randomly_flip_kwds}, p_shuffle: {randomly_shuffle_kwds} ")
    subsims = {}

    briefscales = scales.drop_extra_columns()

    for rep_i in tqdm(range(repetitions), desc="Repetitions"):
        sampled_df, unsampled_df = randomly_partition_scales_bytagseq(
            briefscales.df,
            tag_seq,
            strict_morph_seq=strict_morph_seq,
            keep_core=keep_core)
        logstr = [
            description, f"... randomly subset with tag sequence {tag_seq}"
        ]

        if randomly_replace_kwds is not None:
            replace_p = _get_rand_float(randomly_replace_kwds)
            sampled_df = randomly_replace_keywords(
                sampled_df, error_p=replace_p, possible_values=unsampled_df)

        if randomly_flip_kwds is not None:
            flip_p = _get_rand_float(randomly_flip_kwds)
            sampled_df = randomly_flip_keywords(sampled_df, error_p=flip_p)

        if randomly_shuffle_kwds is not None:
            shuffle_p = _get_rand_float(randomly_shuffle_kwds)
            sampled_df = randomly_shuffle_keywords_within_dimension(
                sampled_df, error_p=shuffle_p)

        # drop any rows where left and right anchors are the same
        mask = sampled_df[gen2_scales.ANCHOR_POS_COL] != sampled_df[gen2_scales.ANCHOR_NEG_COL]
        sampled_df = sampled_df[mask]

        # create a new scaleset that contains only sampled_df
        subsims[(tuple(tag_seq.keys()),
                 rep_i)] = rejoin_into_scaleset(originalScales=briefscales,
                                                sampled_df=sampled_df,
                                                remainder_df=pd.DataFrame(),
                                                logstr=logstr)

    return subsims

def make_random_subscales_loop(pvals : "list[float]", repetitions : int, scales : gen2_scales.ScaleSet,
                             scale_len : "int|list[int]" = 20, description = ""):
    """Top-level function for creating simulations around random short subsets of long scales (NOT by tag).
        Analogous to legacy partially_randomize_scaleset_loop (in gen2_scale_experiments_legacy).
        In each loop iteration, creates a random scale of scale_len term pairs,
        then, if pvals != [0], optionally distorts pval of them by replacing both L and R terms in the pair 
        with other terms from mfscale (that are not already in current scale).
    Args:
        pvals (list[float]): probabilities of random distortion. If [0], no distortion is done.
        repetitions (int): number of repetitions for each pvalue
        scales (gen2_scales.ScaleSet): one or more scales that will be used to create subset scales
        scale_len (int|list[int]): length of each randomly generated scale. If this is a list, each scale length is 
            randomly determined by sampling from this list.
        description (str, default: ""): description to include in each new scaleset
    Returns:
        dict[tuple[float,int], gen2_scales.ScaleSet]: Dictionary of randomly created scalesets
    """
    if not isinstance(scale_len, Sequence):
        scale_len = [scale_len]
    logger.info(f"make_random_subscales_loop: pvals: {pvals}, reps: {repetitions}, length(s): {scale_len})")
    subsims = {}
    for shuffle_p in pvals:
        for rep_i in tqdm(range (0, repetitions), desc = "pvals"):
            # Randomly select a scale length from the list of possible lengths
            target_scale_len = random.choice(scale_len)
            transform_df, retain_df = make_random_subscales(scales, target_scale_len, shuffle_p)
            logstr = [description, f"... randomly subset to {target_scale_len} and distorted {shuffle_p} ({len(transform_df)} of {len(transform_df) + len(retain_df)}"]

            subsims[(shuffle_p, rep_i)] = rejoin_into_scaleset(
                scales, transform_df, retain_df, logstr=logstr)

    return subsims


############################################################################################################
#############                        RANDOMIZATION AND PARTITIONING                         ################
############################################################################################################

def make_random_subscales(scales  : gen2_scales.ScaleSet, target_scale_len : int, shuffle_p : float
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Creates a subscale of each scale of target_scale_len pairs, and then transforms it so that:
         (1-shuffle_p)*target_scale_len pairs remain unchanged, and
         shuffle_p*target_scale_len pairs are randomly shuffled within and across scales.
    Args:
        scales (gen2_scales.ScaleSet): The original scaleset
        target_scale_len (int): Length of each randomly generated scale.
        shuffle_p (float): Proportion of pairs to be shuffled. If 0, no shuffling is done.    
    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Tuple with two DataFrames (transform_df, retain_df)
    """

    # select N rows from the original scale to use as the starting point for the new scale
    # (a portrion of these rows will later be replaced with random terms sampled from remainder_df)
    selected_df, remainder_df = randomly_partition_scales_n(scales.df, target_scale_len, keep_core = True)

    # now partition these into cur_scale_len*shuffle_p pairs to transform and len*(1-shuffle_p) terms to keep as-is.
    # NOTE: As of 12/28/24, all current simulations have shuffle_p = [0], so this code is unused.
    transform_df, retain_df = randomly_partition_scales_prop(selected_df, shuffle_p)

    transform_df = _randomize_column(transform_df, possible_values=remainder_df[gen2_scales.ANCHOR_NEG_COL],
                colname = gen2_scales.ANCHOR_NEG_COL, with_replacement = False)
    transform_df = _randomize_column(transform_df, possible_values=remainder_df[gen2_scales.ANCHOR_POS_COL],
                colname = gen2_scales.ANCHOR_POS_COL, with_replacement = False)

    return transform_df,retain_df


def randomly_shuffle_keywords_within_dimension(df, error_p) -> pd.DataFrame:
    """
    Randomly selects rows from df to transform (probability error_p).
    For each dimension among selected rows, randomly shuffles the anchor_pos or anchor_neg values among its rows.
    Returns a DataFrame with partially shuffled anchor_pos | anchor_neg.
    (It flips a coin to decide which of the two columns to shuffle.)
    """
    rng = np.random.default_rng()  # No seed
    mask = rng.random(len(df)) < error_p

    # Work with a copy to avoid modifying the original DataFrame
    result_df = df.copy()
    result_df['distorted_shuffle'] = False

    if not mask.any():
        return result_df

    idx = np.where(mask)[0]
    dims = df.iloc[idx]['dimension'].values

    # For each unique dimension, shuffle anchors in-place among selected rows
    for dim in np.unique(dims):
        dim_idx = idx[dims == dim]
        if len(dim_idx) > 1:
            # Randomly choose which column to shuffle for this dimension
            col = 'anchor_pos' if rng.random() < 0.5 else 'anchor_neg'
            shuffled = result_df.iloc[dim_idx][col].values
            rng.shuffle(shuffled)
            result_df.iloc[dim_idx, result_df.columns.get_loc(col)] = shuffled

    result_df.iloc[idx, result_df.columns.get_loc('distorted_shuffle')] = True

    return result_df


def randomly_replace_keywords(
        df: pd.DataFrame,
        error_p: float = 0.1,
        possible_values: pd.DataFrame = None) -> pd.DataFrame:
    """ Partitions each scale into cur_scale_len*shuffle_p pairs to transform and len*(1-shuffle_p) terms to keep as-is
    Then randomly replaces the terms in the selected pairs with random terms sampled from the possible_values DataFrame.
    Args:
        df (pd.DataFrame): Input DataFrame containing a scale set (see gen2_scale_fmt.py for details of format)
        error_p (float): Proportion of pairs to be replaced with random terms. If 0, no replacement is done.
        possible_values (pd.DataFrame): DataFrame containing possible values for replacement in columns
            ANCHOR_POS_COL and ANCHOR_NEG_COL. If None, uses the original DataFrame's columns as possible values.
    Returns:
        pd.DataFrame: DataFrame with random errors introduced, containing the same columns as the input DataFrame.
    """
    if possible_values is None:
        possible_values = df

    transform_df, retain_df = randomly_partition_scales(df,
                                                        n=None,
                                                        p=error_p,
                                                        select_core="never")

    transform_df['distorted_replace'] = True
    retain_df['distorted_replace'] = False

    transform_df = _randomize_column(
        transform_df,
        colname=gen2_scales.ANCHOR_NEG_COL,
        possible_values=possible_values[gen2_scales.ANCHOR_POS_COL],
        with_replacement=False)
    transform_df = _randomize_column(
        transform_df,
        colname=gen2_scales.ANCHOR_POS_COL,
        possible_values=possible_values[gen2_scales.ANCHOR_NEG_COL],
        with_replacement=False)

    rejoined_df = pd.concat([transform_df, retain_df])
    rejoined_df.sort_index(inplace=True)
    return rejoined_df


def randomly_flip_keywords(df: pd.DataFrame,
                           error_p: float = 0.1) -> pd.DataFrame:
    """ Partitions each scale into cur_scale_len*shuffle_p pairs to transform and len*(1-shuffle_p) terms to keep as-is
    Then randomly flips the order of the terms in the selected pairs.
    Args:
        df (pd.DataFrame): Input DataFrame containing a scale set (see gen2_scale_fmt.py for details of format)
        error_p (float): Proportion of pairs to be randomly reversed.

    Returns:
        pd.DataFrame: DataFrame with random errors introduced, containing the same columns as the input DataFrame.
    """
    transform_df, retain_df = randomly_partition_scales(df,
                                                        n=None,
                                                        p=error_p,
                                                        select_core="never")
    transform_df['distorted_flip'] = True
    retain_df['distorted_flip'] = False

    orig_transform_df = transform_df.copy()

    transform_df[gen2_scales.ANCHOR_POS_COL], transform_df[gen2_scales.ANCHOR_NEG_COL] = \
        orig_transform_df[gen2_scales.ANCHOR_NEG_COL], orig_transform_df[gen2_scales.ANCHOR_POS_COL]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning) # ignore a phantom FutureWarning from pd.concat
        rejoined_df = pd.concat([transform_df, retain_df])

    rejoined_df.sort_index(inplace=True)
    return rejoined_df


def randomly_partition_scales(
        df: pd.DataFrame,
        n: int = None,
        p: float = None,
        select_core: str = "never") -> "tuple[pd.DataFrame, pd.DataFrame]":
    """
    Randomly partitions each scale in dataframe into two parts, one containing `n` randomly chosen rows
        and the other containing all the remaining rows. (Scales are distinguished by different
        names in the SECTION_COL column.)
    Args:
        * n (int): Number of random rows to sample for each gen2_scales.SECTION_COL value. If None,
            use p instead. Default is None.
        * p (float): Proportion of pairs to sample for each gen2_scales.SECTION_COL value. 
            Used only if n is None. Default is None.
        * df (pd.DataFrame): Input DataFrame containing a scale set.
        * select_core ("always", "never", or None): what to do with core anchor pairs (where easytag=='core'). 
            If "always", always select the core anchors into sampled_df.
            If "never", never select the core anchor into sampled_df.
    
    Returns tuple (pd.DataFrame, pd.DataFrame): 
        Tuple with two subset DataFrames (sampled_df, remainder_df), where:
            sampled_df is the subset containing all the sampled rows (n or p*len(scale) per scale).
            remainder_df is the subset containing all the rows that were not sampled.
    """
    # Create an empty DataFrame to store the sampled subset.
    sampled_df = pd.DataFrame(columns=df.columns)

    # Create a boolean mask to identify the rows that were not sampled.
    not_sampled_mask = pd.Series(True, index=df.index)
    not_sampled_mask = not_sampled_mask.astype(bool)

    # If n is None, we will recalculate n based on p for each scale.
    recalculate_n = (n is None)

    # Iterate over each scale (i.e., each unique value in gen2_scales.SECTION_COL)
    for section in df[gen2_scales.SECTION_COL].unique():
        # Get the rows for the current scale
        section_df = df[df[gen2_scales.SECTION_COL] == section]

        if recalculate_n:
            n = round(len(section_df) * p)
        core_rows = section_df[section_df['easytag'] == 'core']

        if select_core == "always":
            # If we are always selecting core rows, add them to sampled_rows.
            remaining_rows = section_df.drop(core_rows.index)
            if len(remaining_rows) < n:
                sampled_rows = remaining_rows
            else:
                sampled_rows = remaining_rows.sample(n=n - len(core_rows))
            sampled_rows = pd.concat([core_rows, sampled_rows])

        elif select_core == "never":
            # If we are never selecting core rows, just sample n from the other rows.
            remaining_rows = section_df.drop(core_rows.index)
            if len(remaining_rows) < n:
                sampled_rows = remaining_rows
            else:
                sampled_rows = remaining_rows.sample(n=n)

        else:  # If select_core is None, we treat core rows as any other rows.
            sampled_rows = section_df.sample(n=n)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning) # pd.concat is issuing a phantom FutureWarning
            # Append the sampled rows to the sampled subset and update the not_sampled_mask accordingly.
            sampled_df = pd.concat([sampled_df, sampled_rows])
            not_sampled_mask[sampled_rows.index] = False

    # Create the not_sampled subset using the not_sampled_mask.
    not_sampled_df = df[not_sampled_mask].copy()

    return sampled_df, not_sampled_df

def randomly_partition_scales_bytagseq(df: pd.DataFrame, tag_seq: dict[str, int], strict_morph_seq: bool = False, keep_core: bool = True) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """
    Randomly samples each scale in the dataframe, partitioning each into into two parts:
        one containing rows sampled sequentially by tag
        and the other containing all the remaining rows. 
        (Scales are distinguished by different names in the SECTION_COL column.)
    
    Args:
        * df (pd.DataFrame): Input DataFrame containing a scale set (see gen2_scale_fmt.py for details of format)
        * tag_seq (dict[str, int]): Dictionary where keys are tags and values are the number of rows to sample for each tag.
            The numbers of rows can be ints or they can be lists or ranges of ints. In the latter cases, a different n is drawn
            from the list/range each time.
        * strict_morph_seq (bool): If True, morphs can be are included in the sample only if their original source is in the sample.
        * keep_core (bool): Whether to ALWAYS keep the anchor pairs where easytag=='core'
    
    Returns tuple (pd.DataFrame, pd.DataFrame): 
        Tuple with two subset DataFrames (sampled_df, remainder_df), where:
            sampled_df is the subset containing all the sampled rows.
            remainder_df is the subset containing all the rows that were not sampled.
    """
    # Create an empty DataFrame to store the sampled subset.
    sampled_df = pd.DataFrame(columns=df.columns)
    sampled_df = sampled_df.astype(df.dtypes.to_dict())
    # Create a boolean mask to identify the rows that were not sampled.
    not_sampled_mask = np.ones(len(df), dtype=bool)



    if strict_morph_seq:
        _verify_tag_seq(tag_seq)

    # Iterate over each scale (i.e., each unique value in gen2_scales.SECTION_COL)
    for section in df[gen2_scales.SECTION_COL].unique():
        # Get the rows for the current scale
        section_df = df[df[gen2_scales.SECTION_COL] == section]

        if keep_core:
            core_rows = section_df[section_df['easytag'] == 'core']
            remaining_rows = section_df.drop(core_rows.index)
            sampled_rows = core_rows
        else:
            remaining_rows = section_df
            sampled_rows = pd.DataFrame(columns=df.columns)
            sampled_rows = sampled_rows.astype(df.dtypes.to_dict())

        # Iterate over the tags in tag_seq and sample the specified number of rows for each tag
        for tag, howmany in tag_seq.items():
            tag_list = tag.split('|') # Handle tags separated by '|' (or without the separator)
            tag_rows = remaining_rows[remaining_rows['easytag'].isin(tag_list)]
            if strict_morph_seq:
                # Filter out morphs whose source is not in the sample
                tag_rows = tag_rows[tag_rows.apply(
                    lambda row: not row['easytag'].endswith('M') or any(
                        sampled_rows['pair_id'] == row['morph_id']
                    ), axis=1)]
            if len(tag_rows) == 0:
                next

            if isinstance(howmany,int):
                n = howmany
            else:
                n = random.sample(howmany, 1)[0]

            n_to_sample = n if len(tag_rows) >= n else len(tag_rows)
            sampled_tag_rows = tag_rows.sample(n=n_to_sample)
            sampled_rows = pd.concat([sampled_rows, sampled_tag_rows])
            remaining_rows = remaining_rows.drop(sampled_tag_rows.index)

        # Append the sampled rows to the sampled subset and update not_sampled_mask accordingly.
        sampled_df = pd.concat([sampled_df, sampled_rows])
        not_sampled_mask[sampled_rows.index] = False

    # Create the not_sampled subset using not_sampled_mask.
    not_sampled_df = df[not_sampled_mask].copy()

    return sampled_df, not_sampled_df

def _verify_tag_seq(tag_seq: dict[str, int]) -> None:
    """Roughly verify that the tags in tag_seq are in the correct order for strict morph sequence sampling.
    NOTE: this does not catch all possible sequence errors, like presence of coreM without inclusion of core.
    Returns None if the tags are in the correct order, raises ValueError otherwise"""
    tag_list = []
    for tag in tag_seq.keys():
        tag_list += tag.split('|') # Handle tags separated by '|' (or without the separator)
    for i, tag in enumerate(tag_list):
        if tag.endswith('M') and tag != "coreM":
            srctag = tag[:-1]
            if srctag not in tag_list[:i]:
                raise ValueError(f"_verify_tag_seq failed: {tag} is before {srctag} in tag sequence {tag_seq}.")


def randomly_partition_scales_n(
        df: pd.DataFrame,
        n: int = None,
        keep_core: bool = True) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """
    Legacy wrapper for randomly_partition_scales with p=None.
    """
    select_core = "always" if keep_core else None
    return randomly_partition_scales(df, n=n, p=None, select_core=select_core)


def randomly_partition_scales_prop(
        df: pd.DataFrame,
        prop: float,
        keep_core: float = True) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """
    Legacy wrapper for randomly_partition_scales_n with n=None.
    """
    select_core = "always" if keep_core else None
    return randomly_partition_scales(df, n=None, p=prop, select_core=select_core)

def partition_scaleset_by_tag(scales: "gen2_scales.ScaleSet",
                              tag_configs: list[list[str]]):
    """Partition by tag without randomization"""
    newsets = {}
    for i,tag_config in enumerate(tag_configs):
        name = '+'.join(tag_config)
        newsets[(name,i)] = scales.subset_by_easytag(tag_config)
    return newsets

def rejoin_into_scaleset(originalScales: gen2_scales.ScaleSet,
                         sampled_df: pd.DataFrame,
                         remainder_df: pd.DataFrame,
                         logstr: "str | list[str]" = None) -> gen2_scales.ScaleSet:
    """Rejoin the randomly split subsets of scaleset into original scaleset, replacing 
    the scales that it contains (rejoins without using index, then sorts by scale name)

    Args:
        originalScales (gen2_scales.ScaleSet): original scaleset object used to generate the partitions
        sampled_df (pd.DataFrame): the parts of the scaleset that were modified
        remainder_df (pd.DataFrame): the parts of the scaleset that remain unchanged
        logstr (str | list[str], optional): optional line(s) to add to the scaleset's log. Defaults to None.
    """

    sampled_df['randomized'] = True
    remainder_df['randomized'] = False

    newdf = pd.concat([sampled_df, remainder_df]).sort_values(['dimension']) #.sort_index()
    newdf.reset_index(drop=True, inplace=True)

    newscales = originalScales.copy(expand_log=logstr)
    newscales.df = newdf

    return newscales


def evaluate_shuffled_scales(
        shuffled_scales: "dict[tuple[float,int], gen2_scales.ScaleSet]",
        valdata: "pd.DataFrame | dict[pd.Series]",
        suppressLogging: bool = True,
        worker_id: int = -1,
        worker_name: str = None,
        replace_embedding: "gen2_embedding.Gen2Embedding" = None,
        **axis_kwargs) -> "pd.DataFrame":
    """Evaluate the quality of all axes in each of the shuffled (randomized) scale sets 
    by calling their `evaluate_quality` methods (see `gen2_scales.ScaleSet.evaluate_quality)

    Args:
        - shuffled_scales (dict[tuple[float,int], gen2_scales.ScaleSet]): a dictionary of shuffled scalesets,
            where the keys are (proportion_shuffled : float, replication_i : int)--e.g., (0.4,1)--and 
            the items are pd.ScaleSet objects. 
        - valdata ("pd.DataFrame | dict[pd.Series]"): Validation dataset. 
                See `gen2_scales.ScaleSet.corr_human_validation` for details.
        - suppressLogging (bool, optional): Suppress the logging of the underlying processing steps.
            Useful because it prevents Jupyter from being overwhelmed with output. Defaults to True.
        - worker_id (int): Worker id if running *within* a thread in a multithreaded execution (for proper progress bar display).
            If not within a thread, worker_id should be -1 (default).
        - worker_name (str, optional): Optionally, pass a name for this worker thread to prepend to progress bar.
        - replace_embedding (gen2_embedding.Embedding, optional): If not None, permanently replaces the embedding used in the scaleset
            with the one passed here. This is useful if you want to use a different embedding than the one used to create the scaleset.
        **axis_kwargs: keyword args to pass to evaluate_quality (and then corr_human_validation)
                    (and then to construct_axis) (and perhaps eventually the axis constructor)

    Returns:
        pd.DataFrame: a multiindexed dataframe with validation results. The outermost indexes are the same as in
          the `shuffled_scales` argument. The inner dataframes
          are the ones produced by `ScaleSet.evaluate_quality`, with the addition of a 
          'prop_shuffled' column.
    """
    if replace_embedding is not None:
        emname = replace_embedding._metadata.get('name', 'unnamed')
        logger.info(
            f"Replacing the embedding in the shuffled scalesets with provided embedding ({emname}). (This permanently changes the scalesets)."
        )
    with NoScreenLogging(True):
        shuffled_res = {}
        for ix, shuffled_scaleset in tqdm(shuffled_scales.items(),
                                          desc=worker_name):
            if replace_embedding is not None:
                shuffled_scaleset.em = replace_embedding
            else:
                emname = shuffled_scaleset.em._metadata.get('name', 'unnamed')
            shuffled_res[ix] = shuffled_scaleset.evaluate_quality(
                valdata, **axis_kwargs)
            shuffled_res[ix]['embedding'] = emname

    res = pd.concat(shuffled_res)

    return res

############################################################################################################
#############                        RESULTS SUMMARY AND PLOTTING                           ################
############################################################################################################


def summarize_shuffled_results(shuffled_res : pd.DataFrame,
                include_stats : "list[str]"= ['avg_sim_chaff','avg_sim', 'avg_3CosAdd',
                                            'avg_3CosMul', 'prop_shuffled', 'corr_axis_human'],
                exclude_stats : "list[str]" = []) -> pd.DataFrame:
    """Summarize the results of `evaluate_shuffled_scales`, creating a multiindexed dataframe
        where each row corresponds to one statistic calculated on one scale.
    Args:
        shuffled_res (pd.DataFrame): Multiindexed dataframe from `evaluate_shuffled_scales`.
        include_stats (list[str], optional): List of stats to summarize. If None (default), summarize all except `exclude_stats`.
        exclude_stats (list[str], optional): If include_stats is None, summarize all stats except those in exclude_stasts. (Default: [])
    Returns:
        pd.DataFrame: Multiindexed dataframe containing all stats calculated for each scale.
            Each row corresponds to one statistic calculated on one scale.
    """
    exclude_stats += ['section', 'num_analogies', 'unique_pairs', 'avg_antonymy_diff']
    if include_stats is None:
        include_stats = [col for col in shuffled_res.columns if col not in exclude_stats]

    scalecorrs = {}
    for section in shuffled_res['section'].unique():
        curcorrs = shuffled_res.loc[shuffled_res['section'] == section, include_stats].corr()
        scalecorrs[section] = curcorrs

    return pd.concat(scalecorrs).reset_index(names = ["section","statistic"])


def plot_shuffled_results_colored_bysect(shuffled_res: pd.DataFrame,
                          x_vars = ['PairDir', 'CosAdd'],
                          y_vars = ['corr_axis_human', 'prop_shuffled']) -> sns.PairGrid:
    """Create a grid plot of the results of `evaluate_shuffled_scales` stratified by scale, with one scale subplot.
        which compares all stats in x_vars against those in y_vars (usually prop_shuffled and corr_axis_human).
    Args:
        shuffled_res (pd.DataFrame): Multiindexed dataframe from `evaluate_shuffled_scales`.
        x_vars (list[str]) : stats to show as X axes (each gets its own column of plots)
        y_vars (list[str]) : stats to show as Y axes (each gets its own row of plots)

    Returns:
        PairGrid: Grid of plots (x_vars by y_vars). Evaluate it to show in notebook.
    """

    all_stats = x_vars + y_vars + ['section']
    sns_plot = sns.pairplot(shuffled_res[all_stats],
      x_vars = x_vars,
      y_vars = y_vars,
      hue = 'section', kind='reg', plot_kws={'scatter_kws': {'alpha': 0.2, 's': 1}})

    for lh in sns_plot._legend.legendHandles:
        lh.set_alpha(1)
        lh._sizes = [50]

    return sns_plot

def plot_shuffled_results(shuffled_res: pd.DataFrame, section : str = None,
                          x_vars = ['PairDir', 'CosAdd', 'CosMul', 'synonymy', 'antonymy'],
                          y_vars = ['corr_axis_human', 'prop_shuffled']) -> sns.PairGrid:
    """Create a grid plot of the results of `evaluate_shuffled_scales` 
        which compares all stats in x_vars against those in y_vars (usually prop_shuffled and corr_axis_human).
    Args:
        shuffled_res (pd.DataFrame): Multiindexed dataframe from `evaluate_shuffled_scales`.
        section (str or None): if not None (default), subset shuffled_res to only the section in 'section'
        x_vars (list[str]) : stats to show as X axes (each gets its own column of plots)
        y_vars (list[str]) : stats to show as Y axes (each gets its own row of plots)

    Returns:
        PairGrid: Grid of plots (x_vars by y_vars). Evaluate it to show in notebook.
    """
    df = shuffled_res
    if section is not None:
        df = df[df['section']==section]

    sns_plot = sns.pairplot(df,
      x_vars = x_vars,
      y_vars = y_vars,
      hue = 'section',
      kind='reg', plot_kws={'scatter_kws': {'alpha': 0.2, 's': 1}})

    return sns_plot


def plot_shuffled_density(shuffled_res: pd.DataFrame, section : str = None,
                          x_vars = ['PairDir'],
                          y_var = 'corr_axis_human',
                          xlim = None,
                          ylim = None,
                          h = 2.5,
                          w = 2.5,
                          subsample = None):
    df = shuffled_res
    if section is not None:
        df = df[df['section']==section]

    if subsample is not None:
        logger.info(f"Density plot: using {subsample} subsample of dataframe")
        df = df.sample(frac = subsample)

    fig, axs = plt.subplots(ncols = len(x_vars), sharex = False, sharey = True, figsize = (w*len(x_vars), h))
    fig.set_tight_layout(True)

    if isinstance(x_vars, str) or (len(x_vars) == 1):
        axs = [axs] # make subplot return it consistent


    import matplotlib.ticker as ticker

    for x, x_var in enumerate(x_vars):
        ax = axs[x]
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        # values = np.vstack([df[x_var],  df[y_var]])
        # kernel = stats.gaussian_kde(values)(values)
        # sns.scatterplot( data=df, x=x_var, y=y_var, c=kernel, cmap="viridis", ax=ax)
        sns.set_style("whitegrid", {'grid.linestyle': '--'}) # thresh = 0, alpha = 0.8,
        sns.kdeplot( data=df, x=x_var, y=y_var, levels = 10, cmap = "Blues", ax=ax, fill = True, cbar = True)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))

    return fig



def plot_shuffled_results_split_bysect(df : pd.DataFrame, xvar : str = 'PairDir', yvar : str = 'accuracy') -> plt:
    """Create a grid plot of the evaluation results, with one scale's results per subplot.
     The grid tries to be approximately square."""

    # Split the DataFrame by 'section'
    sections = df['section'].unique()

    # Calculate the number of rows and columns for the grid
    num_plots = len(sections)
    dimx = math.isqrt(num_plots)
    dimy = math.ceil(num_plots / dimx)

    fig, axes = plt.subplots(dimx, dimy, figsize=(9, 7.5), sharey = True, sharex = True)
    axes = axes.flatten()

    # Iterate over each section and create a regression plot
    for i, section in enumerate(sections):
        ax = axes[i]

        # Filter the DataFrame for the current section
        section_df = df[df['section'] == section]

        # Plot the regression plot
        sns.regplot(data=section_df, x=xvar, y=yvar, ax=ax, color = 'black', scatter_kws={'color': 'lightblue', 'alpha': 0.5, 's': 20})

        # Set the title of the plot to the section value
        ax.set_title(f'{section}', fontsize = 9.5)

        # Display the Y-axis label only once per row
        if i % dimy != 0:
            ax.set(ylabel=None)

        # Remove x-axis labels for all but the bottom row
        if i < len(sections) - dimy:
            ax.set(xlabel=None)

    # Remove any empty plots
    if len(sections) < len(axes):
        for i in range(len(sections), len(axes)):
            fig.delaxes(axes[i])

    # Adjust the layout and spacing
    fig.tight_layout()

    return plt

def _randomize_column (df : pd.DataFrame, colname : str,
    possible_values : "list[str]" = None, with_replacement : bool = True) -> pd.DataFrame:
    """
    Returns a copy of the DataFrame `df` but with all the values of the column `colname` replace with a random
    sample of values from `possible_values`. 
    To reshuffle existing values, calling with `possible_values` = None and `with_replacement` = False.
    
    Args:
    - df (pd.DataFrame): Input DataFrame.
    - colname (str): Name of the column to be shuffled.
    - possible_values (list[str]): list of possible values from which sample should be drawn. 
        If None (default), the original values in df[colname] are used as the possible values instead.
    - with_replacement (bool): whether the possible values should be sampled with replacement (default: True)
    
    Returns:
    - pd.DataFrame: Copy of the input DataFrame with shuffled column values.
    """
    # Make a copy of the input DataFrame to avoid modifying the original DataFrame.
    shuffled_df = df.copy()

    if possible_values is None:
        possible_values = df[colname].values

    # Determine how many values to sample
    n = len(shuffled_df[colname])

    # Replace column with sampled values
    shuffled_df[colname] = np.random.choice(possible_values, size = n, replace = with_replacement)

    return shuffled_df


def _get_rand_float(src: "list[float] | float | int") -> float:
    """
    Returns a random float from the source, which can be a list of floats, a range, or a single float.
    Args:
        src (list[float] | float | int): Source from which to sample a random float.
            If a list, it is interpreted as a (min,max) and sampled randomly from that range
            Else if a single float, returns that float.
            Else if a single int, converts it to float and returns it.
    Returns:
        float: A random float sampled from the source.
    """
    if pd.api.types.is_list_like(src):
        return random.uniform(src[0], src[1])
    elif isinstance(src, float):
        return src
    else:
        return float(src)
