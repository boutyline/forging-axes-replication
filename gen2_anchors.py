"""Basic operators on vectors, efficiently implemented via numpy.


Created on 7/12/23 by AGB with kudos to ChatGPT."""

import numpy as np
from gen2_embedding import Gen2Embedding
from scipy import spatial
import pandas as pd
from hdw_utils.logger import make_module_logger
from sklearn.decomposition import PCA
# from sklearn.preprocessing import StandardScaler
from gen2_scale_fmt import EASY_TAGS

logger = make_module_logger("gen2_scales")

def cossim(v1 : np.ndarray, v2 : np.ndarray) -> float:
    """Calculate cosine similarity between two ndarrays"""
    return 1-spatial.distance.cosine(v1, v2)

def calc_PCA0_varratio(leftVecs : np.ndarray, rightVecs : np.ndarray) -> "tuple[float,int,int]":
    """Use PCA to find the proportion of variance explained by the first principal component (PC0) 
        of the diff matrix (leftVecs - rightVecs).
    Returns a tuple of [float,int,int]:
        first element: the ratio of variance explained by PC0 over total variance in diff
        second element: number of samples in diff matrix
        third element: number of features 
        analyzed by PCA"""
    diffs = leftVecs - rightVecs
    # diffs = StandardScaler().fit_transform(diffs)
    diffs = diffs / np.linalg.norm(diffs, axis=1)[:, np.newaxis]

    pca1 = PCA(n_components=1)
    pc0 = pca1.fit(diffs)
    return (pca1.explained_variance_ratio_[0], pca1.n_samples_, pca1.n_features_in_)

def avg_CosAdds_to_others(leftVecs : np.ndarray, rightVecs : np.ndarray, euclidean = False) -> np.ndarray:
    """Returns an N-length ndarray of average 3CosAdd accuracies for each (L,R) vector pair, where the accuracy of ith element
        is the average 3CosAdd accuracy of leftTerms[i]:rightTerms[i]::leftTerms[j]:rightTerms[j], solved for rightTerms[j],
        averaged over all j != i.
        Args:
            leftVecs   (ndarray) : N x d ndarray containing N d-dimensional vectors (for l terms in li:ri::lj:rj)
            rightVecs  (ndarray): N x d ndarray containing N d-dimensional vectors (for r terms in li:ri::lj:rj)
            euclidean (bool): should euclidean similarity (1-distance) be used in place of cosine similarity (default: False)
        Returns:
            (N,)-shaped ndarray of avg 3CosAdd accuracies.
    """
    sims = calc_CosAdds_NxN(leftVecs=leftVecs, rightVecs=rightVecs, clearDiags=True, euclidean = euclidean)
    return np.nanmean(sims, axis = 0)


def avg_CosMuls_to_others(leftVecs : np.ndarray, rightVecs : np.ndarray, epsilon = 0.0001) -> np.ndarray:
    """Returns an N x N ndarray of 3CosAdd accuraciesfor each (L,R) vector pair, where the accuracy of ith element
        is the average 3CosAdd accuracy of leftTerms[i]:rightTerms[i]::leftTerms[j]:rightTerms[j], solved for rightTerms[j],
        averaged over all j != i.
        Args:
            leftVecs   (ndarray) : N x d ndarray containing N d-dimensional vectors (for l terms in li:ri::lj:rj)
            rightVecs  (ndarray): N x d ndarray containing N d-dimensional vectors (for r terms in li:ri::lj:rj)
            epsilon (float): noise added to avoid division by zero. Default: 0.0001

        Returns:
            (N,)-shaped ndarray of avg 3CosMul accuracies.
    """
    sims = calc_CosMuls_NxN(leftVecs=leftVecs, rightVecs=rightVecs, epsilon=epsilon, clearDiags=True)
    return np.nanmean(sims, axis = 0)

def avg_cossims_to_others(vecs: np.ndarray) -> np.ndarray:
    """
    Create vector of the average cosine similarities between each vector in `vecs` and all other vectors in `vec`.
    Args:
        vecs (np.ndarray): N x d ndarray of N d-dimensional vectors (i.e., vectors are in rows, coords in columns)
    Returns:
        np.ndarray: N-dimensional array of floats representing the average cosine similarity.
    """
    n = vecs.shape[0]  # Number of vectors in vecs
    similarities = np.zeros(n)

    for i in range(n):
        current_vector = vecs[i]

        # create i's vector of cosine similarities
        cosine_similarities = cossims_to_many(one_vec = current_vector, many_vecs = vecs)

        # Exclude the similarity of the current vector with itself
        cosine_similarities[i] = np.nan

        # Calculate the average cosine similarity for the current vector, omitting NaN values
        similarities[i] = np.nanmean(cosine_similarities)

    return similarities

def cossims_to_many(one_vec : np.ndarray, many_vecs : np.ndarray) -> np.ndarray:
    """
    Returns an N-length array of cosine similarities between `one_vec` and each of N vecs in `many_vecs.
    (Compare to gensim.models.KeyedVectors.cosine_similarities)
    Args:
        one_vec (np.ndarray): d-dimensional target vector
        many_vecs (np.ndarray): N x d ndarray of N d-dimensional vectors (i.e., vectors are in rows, coords in columns)
    Returns:
        np.ndarray[float]: N-dimensional array of cosine similarities between one_vec and N vecs in many_vecs
        
    """
    prod = np.dot(many_vecs, one_vec)
    lens = (np.linalg.norm(many_vecs, axis=1) * np.linalg.norm(one_vec))
    return prod / lens


def eucsims_to_many(one_vec : np.ndarray, many_vecs : np.ndarray) -> np.ndarray:
    """
    Returns an N-length array of euclidean similarities (=-1 * distances) between `one_vec` and each of N vecs in `many_vecs.
    Args:
        one_vec (np.ndarray): d-dimensional target vector
        many_vecs (np.ndarray): N x d ndarray of N d-dimensional vectors (i.e., vectors are in rows, coords in columns)
    Returns:
        np.ndarray[float]: N-dimensional array of euclidean similarities between one_vec and N vecs in many_vecs
    """
    # Calculate the squared differences between the input vector and the matrix of vectors
    squared_diffs = (many_vecs - one_vec) ** 2

    # Sum the squared differences along the specified axis
    sum_squared_diffs = np.sum(squared_diffs, axis=1)

    # Calculate the square root of the summed squared differences
    distances = np.sqrt(sum_squared_diffs)
    similarities = -distances

    return similarities



def cossims_pairwise(vecs1 : np.ndarray, vecs2 : np.ndarray) -> np.ndarray:
    """
    Returns an N-length array of cosine similarities between vectors in `vecs1` and corresponding vecs in `vecs2`.
    Args:
        vecs1 (np.ndarray): N x d ndarray containing N d-dimensional vectors
        vecs2 (np.ndarray): N x d ndarray containing N d-dimensional vectors
    Returns:
        np.ndarray: N-dimensional ndarray where ith entiry is cossim between vecs1[i] and vecs2[i]
    """
    n = vecs1.shape[0]
    similarities = np.zeros(n)
    for i in range(n):
        similarities[i] = cossim(vecs1[i], vecs2[i])
    return similarities

def to01 (csims):
    """
    Transform cosine similarities in csims to 01 range. csims could be a float or an ndaray of any size.
    Args:
        csims: Cossim(s) to transform. either a scalar or a numpy array/ndarray/etc.
    Returns:
        cosine similarities tranlated to [0,1] range, with same dtype and shape as `csims`
    """
    return (csims + 1)/2

def calc_CosAdds_NxN(leftVecs : np.ndarray, rightVecs : np.ndarray, clearDiags : bool = True, euclidean : bool = False) -> np.ndarray:
    """Returns an N x N ndarray of 3CosAdd accuracies, where the accuracy of [i][j]th element
        is the 3CosAdd accuracy of leftTerms[i]:rightTerms[i]::leftTerms[j]:rightTerms[j], 
        solved for rightTerms[j].
        Args:
            leftVecs   (ndarray) : N x d ndarray containing N d-dimensional vectors (for l terms in li:ri::lj:rj)
            rightVecs  (ndarray): N x d ndarray containing N d-dimensional vectors (for r terms in li:ri::lj:rj)
            clearDiags (bool): if True (default), the returning array's diagonal is set to np.nan
            euclidean (bool): whether Euclidean similarity (1 - distance) should be used in place of cosine similarity (default: False)
        Returns:
            N x N ndarray of pairwise 3CosAdd accuracies.
    """

    n = leftVecs.shape[0]
    offsetVecs = rightVecs - leftVecs
    cossims = np.zeros((n,n))
    for i in range(n):
        preds = offsetVecs + leftVecs[i]
        if euclidean:
            cossims[i,:] = eucsims_to_many(rightVecs[i], preds)
        else:
            cossims[i,:] = cossims_to_many(rightVecs[i], preds)

    if clearDiags:
        np.fill_diagonal(cossims, np.nan)
    return cossims

def calc_CosAdds_corexN(leftCoreVec: np.ndarray, rightCoreVec: np.ndarray, leftAltVecs: np.ndarray, rightAltVecs: np.ndarray, euclidean: bool = False) -> np.ndarray:
    """
    Returns an N-length ndarray of 3CosAdd accuracies, where the accuracy of ith element
    is the 3CosAdd accuracy of leftCoreTerm:rightCoreTerm::leftTerms[i]:rightTerms[i].
    
    Args:
        leftCoreVec (np.ndarray): d-dimensional vector for the core left term.
        rightCoreVec (np.ndarray): d-dimensional vector for the core right term.
        leftAltVecs (np.ndarray): N x d ndarray containing N d-dimensional vectors for non-core left terms.
        rightAltVecs (np.ndarray): N x d ndarray containing N d-dimensional vectors for non-core right terms.
        euclidean (bool): whether Euclidean similarity (1 - distance) should be used in place of cosine similarity (default: False)
    
    Returns:
        np.ndarray: N-length array of 3CosAdd accuracies.
    """
    n = leftAltVecs.shape[0]
    coreOffset = rightCoreVec - leftCoreVec
    cossims = np.zeros(n)
    altPreds = leftAltVecs + coreOffset
    if euclidean:
        cossims = eucsims_pairwise(rightAltVecs, altPreds) # not implemented
    else:
        cossims = cossims_pairwise(rightAltVecs, altPreds)
    return cossims

def calc_PairDirs_corexN(leftCoreVec: np.ndarray, rightCoreVec: np.ndarray, leftAltVecs: np.ndarray, rightAltVecs: np.ndarray) -> np.ndarray:
    """
    Returns an N-length ndarray of PairDir accuracies, where the accuracy of ith element
    is the PairDir accuracy of leftCoreTerm:rightCoreTerm::leftTerms[i]:rightTerms[i].
    
    Args:
        leftCoreVec (np.ndarray): d-dimensional vector for the core left term.
        rightCoreVec (np.ndarray): d-dimensional vector for the core right term.
        leftAltVecs (np.ndarray): N x d ndarray containing N d-dimensional vectors for non-core left terms.
        rightAltVecs (np.ndarray): N x d ndarray containing N d-dimensional vectors for non-core right terms.
    
    Returns:
        np.ndarray: N-length array of PairDir accuracies.
    """
    coreOffset = rightCoreVec - leftCoreVec
    altOffsets = rightAltVecs - leftAltVecs
    pairDirs = cossims_to_many(coreOffset, altOffsets)
    return pairDirs


def calc_CosMuls_NxN(leftVecs : np.ndarray, rightVecs : np.ndarray, clearDiags : bool = True, epsilon = 0.0001) -> np.ndarray:
    """Returns an N x N ndarray of 3CosMul accuracies, where the accuracy of [i][j]th element
        is the 3CosMul accuracy of leftTerms[i]:rightTerms[i]::leftTerms[j]:rightTerms[j], 
        solved for rightTerms[j].
        Args:
            leftVecs   (ndarray) : N x d ndarray containing N d-dimensional vectors (for l terms in li:ri::lj:rj)
            rightVecs  (ndarray): N x d ndarray containing N d-dimensional vectors (for r terms in li:ri::lj:rj)
            offsetVecs (ndarray): N x d ndarray containing N d-dimensional vectors (for leftVecs - rightVecs)
            clearDiags (bool): if True (default), the returning array's diagonal is set to np.nan
            epsilon (float): noise added to avoid division by zero. Default: 0.0001

        Returns:
            NxN-shaped ndarray of 3CosMul accuracies.
    """
    n = leftVecs.shape[0]
    cosmuls = np.zeros((n,n))
    for i in range(n):
        target = rightVecs[i]
        cos1 = to01(cossim(leftVecs[i], target))
        cos2 = to01(cossims_to_many(target, rightVecs))
        cos3 = to01(cossims_to_many(target, leftVecs))

        cosmuls[i:] = (cos1 * cos2) / (cos3 + epsilon)

    if clearDiags:
        np.fill_diagonal(cosmuls, np.nan)

    return cosmuls


class AnchorSet:
    """An anchor set designed for simulations."""

    def __init__(self, df: pd.DataFrame, em: Gen2Embedding, epsilon=0.00001):
        self.df = df.copy()
        self.em = em
        self.leftVecs = self._words_to_ndarray(self.leftTerms)
        self.rightVecs = self._words_to_ndarray(self.rightTerms)

        try:
            self.leftCoreVec = self.em[self.leftCoreTerm]
            self.rightCoreVec = self.em[self.rightCoreTerm]
        except ValueError:  # no core term or 2+ core terms
            self.leftCoreVec = None
            self.rightCoreVec = None

        self.leftAltVecs = self._words_to_ndarray(self.leftAltTerms)
        self.rightAltVecs = self._words_to_ndarray(self.rightAltTerms)

        self.epsilon = epsilon

    @property
    def leftTerms(self):
        return list(self.df['anchor_pos'])

    @property
    def rightTerms(self):
        return list(self.df['anchor_neg'])

    @property
    def leftCoreTerm(self):
        core_row = self.df[self.df['easytag'] == 'core']
        if len(core_row) != 1:
            raise ValueError(
                f"There should be exactly one row with 'easytag' = 'core' ({core_row.index})"
            )
        return core_row['anchor_pos'].values[0]

    @property
    def rightCoreTerm(self):
        core_row = self.df[self.df['easytag'] == 'core']
        if len(core_row) != 1:
            raise ValueError(
                "There should be exactly one row with 'easytag' = 'core'.")
        return core_row['anchor_neg'].values[0]

    @property
    def leftAltTerms(self):
        """The left terms that are not the core term."""
        alt_rows = self.df[self.df['easytag'] != 'core']
        return list(alt_rows['anchor_pos'])

    @property
    def rightAltTerms(self):
        """The right terms that are not the core term."""
        alt_rows = self.df[self.df['easytag'] != 'core']
        return list(alt_rows['anchor_neg'])

    def drop(self, leftTerm=None, rightTerm=None) -> "AnchorSet":
        """Drop rows from the dataframe based on the given criteria."""
        selector = pd.Series([False] * len(self.df))
        if leftTerm is None and rightTerm is None:
            raise ValueError(
                "At least one of leftTerm or rightTerm must be provided.")
        elif leftTerm is not None and rightTerm is None:
            selector = self.df['anchor_pos'] == leftTerm
        elif leftTerm is None and rightTerm is not None:
            selector = self.df['anchor_neg'] == rightTerm
        else:
            selector = (self.df['anchor_pos']
                        == leftTerm) & (self.df['anchor_neg'] == rightTerm)

        if sum(selector) == 0:
            raise ValueError("No rows match the given criteria.")
        else:
            logger.info(f"Dropping {sum(selector)} rows.")
            newdf = self.df[~selector]
            return AnchorSet(newdf, self.em, self.epsilon)

    def __repr__(self):
        return self.df.__repr__()

    def _set_nan_for_core(self, vec: np.ndarray) -> np.ndarray:
        """
        Takes a vector of the same length as self.leftTerms and sets the 
        element that matches the position of 'core' within self.df['easytag'] to np.nan.
        
        Args:
            vec (np.ndarray): A vector of the same length as self.leftTerms.
        
        Returns:
            np.ndarray: The modified vector with np.nan at the 'core' position.
        """
        if len(vec) != len(self.leftTerms):
            raise ValueError(
                "Length of vec must match the length of leftTerms.")

        core_iloc = self.df.reset_index().index[self.df['easytag'] ==
                                                'core'][0]
        vec[core_iloc] = np.nan

        return vec

    def pprint(self,
               sortby=['PairDir'],
               includeCols=[
                   'anchor_pos', 'anchor_neg', 'dimension', 'easytag',
                   'synonymy', 'antonymy', 'PairDir'
               ]):
        dfcopy = self.df.copy().reset_index(drop=True)
        statdf = self.calc_anchor_pair_stats(includeLR=False,
                                             includeTags=False)
        merged = pd.concat([dfcopy, pd.DataFrame(statdf)], axis=1)
        merged = merged[includeCols].sort_values(sortby, ascending=False)
        #styled = merged.style.background_gradient(cmap='viridis', axis=0)
        return merged

    def suggestPair(self,
                    leftTerm: str = None,
                    rightTerm: str = None,
                    newOnly: bool = False,
                    consider: int = None,
                    sorted: bool = True) -> "pd.Series[float]":
        """Suggests rightTerm candidates for a given leftTerm, and vice versa.
        Args:
            leftTerm (str): The left term for which to suggest right terms. Takes precedence over rightTerm.
            rightTerm (str): The right term for which to suggest left terms.
            newOnly (bool): If True, only suggest terms that are not already in the anchor set.
            consider (int): The number of candidate words from vocab to consider (with Google News embedding, these are
                the n most common words). If None, all candidates are considered.
            sorted (bool): If True, the suggestions are sorted in descending order of relevance.
        Returns:
            pd.Series (str:float): A series of candidate words and their PairDir scores.
        """

        if rightTerm is None:  # given a left term, suggest right terms
            givenAntonym = leftTerm
            antonymVec = self.em[givenAntonym]
            scaleOffsets = self.leftVecs - self.rightVecs
        elif leftTerm is None:  # given a right term, suggest left terms
            givenAntonym = rightTerm
            antonymVec = self.em[givenAntonym]
            scaleOffsets = self.rightVecs - self.leftVecs

        if consider is not None:
            vocab = list(self.em.vocab)[:consider]
            logger.warning(
                f"Warning: considering only the first {consider} words in the vocabulary."
            )
        else:
            vocab = self.em.vocab

        if newOnly:
            vocab = [
                word for word in vocab if word not in self.leftTerms +
                self.rightTerms + [givenAntonym]
            ]
        else:
            vocab = [word for word in vocab if word != givenAntonym]

        def evalCandidate(candidate: str):
            candidateOffset = antonymVec - self.em[candidate]
            return np.mean(cossims_to_many(candidateOffset, scaleOffsets))

        suggdict = {candidate: evalCandidate(candidate) for candidate in vocab}
        suggestions = pd.Series(suggdict)
        if sorted:
            suggestions = suggestions.sort_values(ascending=False)
        return suggestions

    def drawN(self,
              N=5,
              include=['synonym', 'other'],
              keep_core=True) -> "AnchorSet":
        """Creates a new AnchorSet with a dataframe that is a random subset of the current anchor set's dataframe rows.
        Args:
            N (int): Number of rows in the new dataframe.
            include (list): List of 'easytag' values to include in the new dataframe.
            keep_core (bool): If True, the first row selected into the new dataframe should be the one where 'easytag' = 'core'.
        Returns:
            AnchorSet: A new AnchorSet instance with the subset dataframe.
        """
        if keep_core:
            core_row = self.df[self.df['easytag'] == 'core']
            if len(core_row) != 1:
                raise ValueError(
                    "If keep_core == True, there should be exactly one row with easytag = 'core'"
                )
            N -= 1
        else:
            core_row = pd.DataFrame()

        subset_df = self.df[self.df['easytag'].isin(include)]
        if len(subset_df) < N:
            raise ValueError("Not enough rows to sample from.")

        sampled_df = subset_df.sample(n=N)
        new_df = pd.concat([core_row, sampled_df])

        return AnchorSet(new_df, self.em, self.epsilon)

    def calc_pairdirs(self) -> np.ndarray:
        """Calculates PairDir statistics for each anchor pair in the anchor set.
        Returns:
            An ndarray of PairDir values (one for each anchor pair).
            (Take the mean of this array to get the overall PairDir statistic for the anchor set.)
        """
        return avg_cossims_to_others(self.leftVecs - self.rightVecs)

    def get_stats(self,
                  includeLR: bool = False,
                  includeTags: bool = True) -> "dict[str,float]":
        """Returns a dict of overall statistics for the anchor set.
        includeLR (bool; default: False):
            Should separate stats for left and right anchors be returned?
            If False, they are dropped."""
        rawstats = self.calc_anchor_pair_stats(includeLR=includeLR,
                                               includeTags=includeTags)
        meanstats = {
            statname: np.nanmean(rawstats[statname])
            for statname in rawstats.keys()
        }
        meanstats['length'] = len(self.leftTerms)
        meanstats['PC0vratio'] = calc_PCA0_varratio(self.leftVecs,
                                                    self.rightVecs)[0]
        return meanstats

    # def summarize_easytags(self) -> dict[str,float]:
    #     """Return the proportion of the scale composed of each shortkey.
    #     If easytags are not present, returns None."""
    #     if 'easytag' not in self.df.columns:
    #         return None

    #     vals = {}
    #     for tag in EASY_TAGS:
    #         vals['pr_' + tag] = (self.df['easytag'] == tag).sum() / len(self.df)

    def calc_anchor_pair_stats(
            self,
            includeLR: bool = False,
            includeTags: bool = True,
            includeDistortions: bool = True,
            includeCoreStats: bool = False,
            include3CosStats: bool = True,
            includeFreqStats: bool = True,
            includeAnchorNames: bool = False) -> "dict[str,np.ndarray]":
        """Creates a dictionary of raw per-anchor-pair stats (a dict of ndarrays without names)
        Returns:
            A dict where keys are stat names and values are N-length arrays of average metrics for each anchor pair
        """
        stats = {}
        if includeAnchorNames:
            stats['leftTerms'] = self.leftTerms
            stats['rightTerms'] = self.rightTerms
        stats['synonymy_l'] = avg_cossims_to_others(self.leftVecs)
        stats['synonymy_r'] = avg_cossims_to_others(self.rightVecs)

        stats['synonymy'] = (stats['synonymy_l'] + stats['synonymy_r']) / 2
        stats['antonymy'] = cossims_pairwise(self.leftVecs, self.rightVecs)
        stats['PairDir'] = avg_cossims_to_others(self.leftVecs -
                                                 self.rightVecs)

        if include3CosStats:
            stats['CosAdd_l'] = avg_CosAdds_to_others(self.rightVecs,
                                                      self.leftVecs)
            stats['CosMul_l'] = avg_CosMuls_to_others(self.rightVecs,
                                                      self.leftVecs,
                                                      epsilon=self.epsilon)

            stats['CosAdd_r'] = avg_CosAdds_to_others(self.leftVecs,
                                                      self.rightVecs)
            stats['CosMul_r'] = avg_CosMuls_to_others(self.leftVecs,
                                                      self.rightVecs,
                                                      epsilon=self.epsilon)

            stats['CosAdd'] = (stats['CosAdd_l'] + stats['CosAdd_r']) / 2
            stats['CosMul'] = (stats['CosMul_l'] + stats['CosMul_r']) / 2

        if includeCoreStats:
            if self.leftCoreVec is not None:
                stats['synonymyCore_l'] = self._set_nan_for_core(
                    cossims_to_many(self.leftCoreVec, self.leftVecs))
                stats['synonymyCore_r'] = self._set_nan_for_core(
                    cossims_to_many(self.rightCoreVec, self.rightVecs))
                stats['synonymyCore'] = (stats['synonymyCore_l'] +
                                         stats['synonymyCore_r']) / 2
                stats['PairDirCore'] = self._set_nan_for_core(
                    calc_PairDirs_corexN(self.leftCoreVec, self.rightCoreVec,
                                         self.leftVecs, self.rightVecs))
                stats['CosAddCore'] = self._set_nan_for_core(
                    calc_CosAdds_corexN(self.leftCoreVec, self.rightCoreVec,
                                        self.leftVecs, self.rightVecs))
            else:  # cannot calculate core stats bcs there is no core pair (or multiple cores present)
                stats['synonymyCore_l'] = stats['synonymyCore_r'] = stats[
                    'synonymyCore'] = stats['PairDirCore'] = stats[
                        'CosAddCore'] = np.nan

        if includeFreqStats:
            # stats['EucAdd']     = avg_CosAdds_to_others(self.leftVecs, self.rightVecs, euclidean=True)
            stats['freq_l'] = list(self.em.freq_known(self.leftTerms).values())
            stats['freq_r'] = list(self.em.freq_known(self.rightTerms).values())
            stats['freq'] = [(l + r) / 2
                             for l, r in zip(stats['freq_l'], stats['freq_r'])]
            # stats['freq_diff'] = [
            #     l - r for l, r in zip(stats['freq_l'], stats['freq_r'])
            # ]
            stats['logfreq_l'] = np.log(stats['freq_l'])
            stats['logfreq_r'] = np.log(stats['freq_r'])
            stats['logfreq'] = np.log(stats['freq'])
            # stats['logfreq_diff'] = [
            #     l - r for l, r in zip(stats['logfreq_l'], stats['logfreq_r'])
            # ]

        if includeTags and 'easytag' in self.df.columns:
            for tag in EASY_TAGS:
                stats['tag_' + tag] = (self.df['easytag'] == tag)
        if includeDistortions:
            try:
                stats['distorted_flip'] = self.df[
                    'distorted_flip'].values.astype(int)
            except KeyError:
                stats['distorted_flip'] = 0
            try:
                stats['distorted_replace'] = self.df[
                    'distorted_replace'].values.astype(int)
            except KeyError:
                stats['distorted_replace'] = 0
            try:
                stats['distorted_shuffle'] = self.df[
                    'distorted_shuffle'].values.astype(int)
            except KeyError:
                stats['distorted_shuffle'] = 0
        if not includeLR:
            # remove left and right stats
            stats = {
                key: value
                for key, value in stats.items()
                if not (key.endswith('_l') or key.endswith('_r'))
            }

        return stats

    def _words_to_ndarray(self, words: "list[str]") -> np.ndarray:
        """Look up each of N word in 'words' in d-dimensional embedding and return an N X d ndarray of their vecs"""
        vecs = [self.em[word] for word in words]
        return np.stack(vecs)
