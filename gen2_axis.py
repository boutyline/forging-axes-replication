"""
Classes for supporting multiaxes (axes that span multiple decades/embeddings)

New design: Gen2Axis is now the main "unit" of axis storage, replacing HDwAxis.
    Unlike HDwAxis, Gen2Axis is a "canned" axis with all projections pre-calculated (no embedding.)
    The "live" axis connected to a full embedding is now Gen2LiveAxis. 


Refactored from hdw_legacy.hdw_axis and hdw_canned_axis by AGB on 9/24/22.
"""
import numpy as np
import pandas as pd
import scipy as sp
from hdw_utils.timer import Timer
import matplotlib as mpl
from matplotlib import pyplot as plt
import seaborn as sns
from collections import OrderedDict
from scipy import spatial
from gen2_liveaxis import Gen2LiveAxis
from hdw_utils.logger import make_module_logger
import statsmodels.api as sm

from gen2_canned import CannedVocabMixin

logger = make_module_logger("gen2_axis")


def cossim(v1, v2):
    return 1-spatial.distance.cosine(v1, v2)


class Gen2Axis(CannedVocabMixin, Gen2LiveAxis): # Mixin is first so it can override LiveAxis functions
    """A 'canned' axis without an embedding. (Projections are looked up in a cache instead 
            of calculated via embedding.)
       Note that a lot of the basic functionality is in the CannedVocabMixin."""

    def __init__(self, vocab: OrderedDict, metadata: dict, transformLog: dict,
                 leftTerms: "list[str]", rightTerms: "list[str]",
                 leftName: str,  rightName: str,
                 verbose: bool):

        self.vocab = vocab

        if transformLog is None:
            self.transformLog = self.makeBlankTransformLog()
        else:
            self.transformLog = transformLog.copy()
            
        self.transformLog['canned'] = True
        self.leftTerms = list(leftTerms)
        self.rightTerms = list(rightTerms)
        self.leftName = leftName
        self.rightName = rightName

        self.verbose = verbose
        self._metadata = metadata.copy()

        self._em = None
        self.axis = None

    @classmethod
    def fromAxis(ThisClass, source: Gen2LiveAxis,
                 vocab : OrderedDict = None, metadata : dict = None, transformLog : dict = None,
                 **kwargs):
        """Copy constructor that creates a canned axis from a live (or canned) axis's vocab. 
           Args:  
                vocab (dict or None), metadata (dict or None), and transformLog (dict or None): Axis
                 creation parameters. If None, use axis.vocab, axis.metadata, and axis.transformLog.
        """
        return ThisClass(vocab=vocab if vocab is not None else source.vocab,
                         metadata=metadata if metadata is not None else source.metadata,
                         transformLog=transformLog if transformLog is not None else source.transformLog,
                         leftTerms=source.leftTerms,  rightTerms=source.rightTerms,
                         leftName=source.leftName,    rightName=source.rightName,
                         verbose=source.verbose,      **kwargs)

    def canned(self, *args, **kwargs):
        """For compatibility with code that expects a live axis"""
        return self

    #### BASIC ACCESSORS ###

    @property
    def metadata(self):
        """Accessor."""
        return self._metadata

    ### ANALYSES ###

    def hist(self, terms: "list[str]" = None, target_percs=[5, 10, 25], bins=100, **kwargs):
        """
        Plot a histogram of terms' projection scores, coloring them by percentile
        Args:
            terms (list[str] or None): if None (default), use all known terms
                else, plot histogram of the indicated terms
            target_percs (list[int]): which percentiles should be colored? For each p, colors both x<p and x>(100-p).
            bins (int): number of bins (default: 100)
            **kwargs: passed on to plt.hist
        """
        if terms is None:
            values = list(self.vocab.values())
        else:
            keys = self.vocab.keys() & terms
            values = [self.vocab[key] for key in keys]

        vdf = pd.DataFrame()
        vdf['projections'] = values

        if len(target_percs):
            vdf['percentile'] = "other"
            target_percs = sorted(target_percs, reverse = True)

            for perc in target_percs:
                targl, targr = np.percentile(values, [perc, 100-perc])
                pname = f"top/bottom {perc}%"
                vdf.loc[vdf['projections'] < targl, "percentile"] = pname
                vdf.loc[vdf['projections'] > targr, "percentile"] = pname
            hue = "percentile"
        else:
            hue = None
        

        sns.set_style("whitegrid", {'grid.linestyle': '--'})
        fig, ax = plt.subplots()
        if self.transformLog['zScored']:
            ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1))
        else:
            ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))

        if self.transformLog['oneEndpoint']:
            ax.set_xlabel(f"        \u2192 {self.leftName}")
        else:
            ax.set_xlabel(f"{self.rightName}     \u2194     {self.leftName}")
        graph = sns.histplot(data=vdf, x="projections", hue=hue, bins=bins,
                    multiple="stack", **kwargs)
        graph.axvline(0, color="black")
        skew = self.skew()
        labelstr = f"skew={skew['skew']:+.3f}\n    (p<{skew['test'][1]:.3f})"
        self._add_infobox(ax, labelstr=labelstr, where="topleft")


    def qqplot(self, terms : "list[str]" = None) -> None:
        """Plot a Q.Q. plot of the distribution.
           Args:
                terms (list[str]): terms whose projection distro should be plotted. 
                If None (default), plot all terms.
        """
        if terms is None:
            values = list(self.vocab.values())
        else:
            keys = self.vocab.keys() & terms
            values = [self.vocab[key] for key in keys]

        fig, ax = plt.subplots()
        sm.qqplot(data=np.array([values]), line='45')
   
        self._add_infobox(ax, labelstr = "Q.Q.")

    def _add_infobox(self, mpl_ax, labelstr = None, where = "topleft") -> None:
        """Adds an infobox overlay to a plot with brief summary of the axis.
           Args:
                mpl_ax: matplot axis from, e.g., fig,ax = plt.subplots()
                labelstr(str, optional): Name to print at the top of the infobox
                where (str): one of "topleft", "topright", "bottomleft", "bottomright".
        """
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        text = []
        if labelstr is not None:
            text += [f"{labelstr}"]
        text += [f"{self.metadata['startYear']}s"]

        ch = dict(YESZ = "z", NOTZ = '\u2221', CANNED = '\u25cd', UNCANNED = '\u25cc', 
            SUBSET = '\u25E8', NOSUBSET = '\u25a0', ONEEND = '\u2190', TWOEND = '\u2194',
            CHECK='\u2611', NOCHECK='\u2610') # CHECK and NOCHECK are unused
        
        transforms = ch["CANNED"] if self.transformLog['canned'] else ch["UNCANNED"]
        transforms += ch["YESZ"]   if self.transformLog['zScored'] else ch["NOTZ"]
        transforms += ch["SUBSET"] if self.transformLog['subsetted'] else ch["NOSUBSET"]
        transforms += ch["ONEEND"] if self.transformLog['oneEndpoint'] else ch["TWOEND"]
        text += [transforms]
        
        loc = {"topleft": (0.05, 0.95), "topright": (0.88, 0.95), "bottomleft":(0.05, 0.12), "bottomright": (0.88,0.12)}
        textstr = '\n'.join(text)
        mpl_ax.text(loc[where][0], loc[where][1], textstr, transform=mpl_ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)

    def makeReport(self) -> pd.DataFrame:
        """Generated a report about the distribution of the items in the cache. 
           Rank and order the words in cache by their projection score.
           Returns pd.Series(str: float): ordered Series-based dictionary of ranks
        """
        df = pd.DataFrame(self.vocab.items(), columns=["term", "proj"])
        df['rank'] = df['proj'].rank()
        df['perc'] = df['rank']/len(df['rank'])
        df.index = df['term']
        del df['term']
        return df.sort_values(by='rank')
        
    def skew(self):
        """Return a measure of skewdness and its statistical test against null"""
        return {"skew": sp.stats.skew(self.values()), "test": sp.stats.skewtest(self.values())}

    ### AXIS TRANSFORMATIONS ###

    def zScored(self) -> "Gen2Axis":
        """Creates a new axis, the cache of which is a z-scored version of this one."""
        zScoredVocab = self._zScoreCache(self.vocab)
        newTransLog = {**self.transformLog, 'zScored': True}
        newAxis = type(self).fromAxis(
            self, vocab=zScoredVocab, transformLog=newTransLog)

        return newAxis

    @staticmethod
    def _zScoreCache(vocab: "dict[str, float]") -> "dict[str,float]":
        """zScore the cache, returning a copy"""
        # this creates a copy (so we are not modifying the original cache)
        keys, vals = zip(*vocab.items()) 
        z = sp.stats.zscore(vals)
        return dict(zip(keys, z))

    ### FUNCTIONS FOR SUBSETTING AXIS ###

    def subsetToExtremes(self, lt_perc, gt_perc = None):
        """Returns copy of axis keeping only values in the extreme percentiles.
           Args:
                lt_perc (float): keep values if they are < this percentile in [0,100].
                gt_perc (float or None): if float, keep values that are > this percentile in [0,100].
                        If None, set this to 100-lte_perc.
           Returns: axis copy containing only elements < lt_perc or > gt_perc."""
        if gt_perc is None:
            gt_perc = 100 - lt_perc
        lt_val, gt_val = np.percentile(list(self.vocab.values()), [lt_perc, gt_perc])
        RULE = lambda _, value: (value < lt_val) or (value > gt_val)
        return self.subsetByRule(RULE)

    ### Functions for collapsing multiple axes (e.g., bootstraps) into one """

    @staticmethod
    def averageAxes(axes: "list[object]"):
        """Averages all the axes in `axes` (term-wise). Wrapper for `self.average`."""
        return axes[0].average(axes[1:])

    def average(self, others, comment=None):
        """Construct a new cached axis where each term's projection is 
            the average of its projection on all other axis (others), 
            net of each axis's baseline."""
        with Timer("Averaging axes") as t1:
            words = self.getWordsInCommon(others)

            newCache = dict.fromkeys(words)
            allax = others + [self]
            for word in words:
                newCache[word] = sum(ax[word] for ax in allax)/len(allax)

            originalStackIndexes = sorted(
                [ax.em.metadata.get('stackIndex', -1) for ax in allax])
            originalBootIndexes = sorted(
                [ax.em.metadata.get('bootstrapIndex', -1) for ax in allax])

            # all the same
            if all(x == originalStackIndexes[0] for x in originalStackIndexes):
                stackIndex = originalStackIndexes[0]
            else:
                stackIndex = -100

            # all the same
            if all(x == originalBootIndexes[0] for x in originalBootIndexes):
                bootIndex = originalBootIndexes[0]
            else:
                bootIndex = -100

            return self.fromAxis(source=self, vocab=newCache, baseline=0,
                                 stackIndex=stackIndex,
                                 bootstrapIndex=bootIndex,
                                 comment=comment,
                                 originalStackIndexes=originalStackIndexes,
                                 originalBootIndexes=originalBootIndexes)

